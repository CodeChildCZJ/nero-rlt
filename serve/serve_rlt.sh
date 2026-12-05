#!/bin/bash
# NERO RLT service (loopback only). The robot client reaches it through an SSH tunnel:
#   ssh -N -L 18505:127.0.0.1:18505 <user>@<gpu-host>
#
# Usage (on GPU host):
#   REAL=/path/to/workspace SERVE_GPU=0 RUN=socket_rlt_r1 TOKEN=<token dir> STEP=15000 serve/serve_rlt.sh [extra flags...]
# Extra flags = paper switches, e.g.  --actor-mode direct  --update-mode async  --rl-phases insert
#                                     --max-exploration-scale 1.0
# Defaults follow the so101-pi05-rlt recipe (residual actor, episode barrier, both phases, beta 100/30).
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
: "${SERVE_GPU:?SERVE_GPU required (nvidia-smi first; 223 GPUs are shared)}"
: "${RUN:?RUN required (run-root name under rlt/runs; a new name = a new learner)}"
: "${TOKEN:?TOKEN required (RL-token checkpoint dir)}"
STEP=${STEP:-15000}
CFG=${CFG:-pi05_nero_b3_socket_v1}
EXP=${EXP:-socket_v1_bs16_30k_noema}
CKPT=${CKPT:-$REAL/ckpt/$CFG/$EXP/$STEP}
PORT=${PORT:-18505}
PROMPT=${PROMPT:-plug the white charger into the socket closest to the power cord}
TASK=${TASK:-socket}
[ -d "$CKPT/params" ] || { echo "FATAL: no params in $CKPT" >&2; exit 1; }
grep -q '"untrained_smoke_only": true' "$TOKEN/manifest.json" && { echo "FATAL: $TOKEN is an untrained smoke token" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$SERVE_GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${SERVE_MEM:-0.30} HF_HUB_OFFLINE=1 TMPDIR=$REAL/tmp
export PYTHONPATH=$REAL/rlt/nero_rlt:$REAL/tools/preload_pyarrow${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$REAL/rlt/runs" "$REAL/rlt/logs"
cd "$REAL/code/openpi-agilex"
echo "[rlt] ckpt=$CKPT token=$TOKEN run=$REAL/rlt/runs/$RUN port=$PORT gpu=$SERVE_GPU" >&2
exec .venv/bin/python -m nero_rlt.server --task "$TASK" --backend openpi --host 127.0.0.1 --port "$PORT" \
  --openpi-root "$REAL/code/openpi-agilex" --checkpoint "$CKPT" --checkpoint-id "${CFG#pi05_nero_b3_}_$STEP" \
  --config "${CFG}_serve" --prompt "$PROMPT" --token-checkpoint "$TOKEN" --run-root "$REAL/rlt/runs/$RUN" \
  --min-free-gib "${MIN_FREE_GIB:-50}" "$@"
