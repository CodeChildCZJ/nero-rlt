#!/bin/bash
# RL-token pipeline: 1) cache frozen image-prefix features  2) train the encoder/decoder token.
#
#   REAL=/path/to/workspace SERVE_GPU=0 DATASET=<lerobot root> TRAIN_EPISODES=0-49 VAL_EPISODES=50-59 \
#     OUT=$REAL/rlt/token/socket_v1_15000 serve/token_pipeline.sh
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
: "${SERVE_GPU:?}"; : "${DATASET:?}"; : "${TRAIN_EPISODES:?}"; : "${VAL_EPISODES:?}"; : "${OUT:?}"
STEP=${STEP:-15000}
CFG=${CFG:-pi05_nero_b3_socket_v1}
EXP=${EXP:-socket_v1_bs16_30k_noema}
CKPT=${CKPT:-$REAL/ckpt/$CFG/$EXP/$STEP}
PROMPT=${PROMPT:-plug the white charger into the socket closest to the power cord}
STRIDE=${STRIDE:-10}
export CUDA_VISIBLE_DEVICES=$SERVE_GPU XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 TMPDIR=$REAL/tmp
export XLA_PYTHON_CLIENT_MEM_FRACTION=${SERVE_MEM:-0.30}
PRE=$REAL/tools/preload_pyarrow; [ -d "$PRE" ] || PRE=
export PYTHONPATH=$REAL/rlt/nero_rlt${PRE:+:$PRE}${PYTHONPATH:+:$PYTHONPATH}
PY=$REAL/code/openpi-agilex/.venv/bin/python   # cache: frozen pi0.5 (JAX)
TRAIN_PY=${TRAIN_PY:-$PY}                     # token: torch (175 sm_120 -> code/nero_rlt_venv, cu128)
STAGE=${STAGE:-all}                           # cache | train | all
cd "$REAL/code/openpi-agilex"
common=(--openpi-root "$REAL/code/openpi-agilex" --checkpoint "$CKPT" --checkpoint-id "${CFG#pi05_nero_b3_}_$STEP"
        --config "$CFG" --prompt "$PROMPT" --repo-id "local/${CFG#pi05_nero_b3_}" --dataset-root "$DATASET"
        --frame-stride "$STRIDE" --min-free-gib "${MIN_FREE_GIB:-50}")
[ "$STAGE" = train ] || [ -d "$OUT/cache_train" ] || $PY -m nero_rlt.cache_embeddings "${common[@]}" --episodes "$TRAIN_EPISODES" \
  --output "$OUT/cache_train" --max-samples "${TRAIN_MAX:-1000}"
[ "$STAGE" = train ] || [ -d "$OUT/cache_val" ] || $PY -m nero_rlt.cache_embeddings "${common[@]}" --episodes "$VAL_EPISODES" \
  --output "$OUT/cache_val" --max-samples "${VAL_MAX:-300}"
[ "$STAGE" = cache ] && exit 0
$TRAIN_PY -m nero_rlt.train_token --cache "$OUT/cache_train" --validation-cache "$OUT/cache_val" --output "$OUT/token" \
  --steps "${TOKEN_STEPS:-5000}" --batch-size 2 --lr 1e-4 --encoder-layers 2 --decoder-layers 2 --heads 8 \
  --feedforward-dim 4096 --eval-every 250 --seed 1000 --device cuda --min-free-gib "${MIN_FREE_GIB:-50}"
