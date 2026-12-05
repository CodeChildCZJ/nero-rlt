#!/bin/bash
# Overnight offline RLT chain for one base on 175 (no robot, loopback):
#   wait for the embedding caches -> token (episode-disjoint val, gate) -> token_all (all episodes, final)
#   -> offline_rlt.sh with token_all (import, service ingest, stop, tuning bootstrap with held-out episodes)
#
#   BASE=dag1_5999 GPU=0 PORT=18505 serve/overnight.sh
#   BASE=v1_29999  GPU=1 PORT=18506 serve/overnight.sh
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
: "${BASE:?}"; : "${GPU:?}"; : "${PORT:?}"
case $BASE in
  dag1_5999) CFG=pi05_nero_b3_socket_v1_dag1; EXP=socket_v1_dag1_from15k_6k; STEP=5999 ;;
  v1_29999)  CFG=pi05_nero_b3_socket_v1;      EXP=socket_v1_bs16_30k_noema;  STEP=29999 ;;
  *) echo "unknown BASE $BASE" >&2; exit 1 ;;
esac
SRC=$REAL/rlt/nero_rlt
VENV=$REAL/code/nero_rlt_venv/bin/python
OUT=$REAL/rlt/token/$BASE
DATASET=$REAL/data/lerobot/local/socket_v1_dag1
say() { echo "[overnight $BASE $(date +%H:%M:%S)] $*"; }
export TMPDIR=$REAL/tmp PYTHONPATH=$SRC

while pgrep -f -- "--output $OUT/cache" >/dev/null; do sleep 30; done
[ -f "$OUT/cache_train/manifest.json" ] && [ -f "$OUT/cache_val/manifest.json" ] || { say "caches missing"; exit 1; }
say "caches ready"

TOKEN_ARGS=(--steps "${TOKEN_STEPS:-5000}" --batch-size 2 --lr 1e-4 --encoder-layers 2 --decoder-layers 2 --heads 8
            --feedforward-dim 4096 --eval-every 250 --seed 1000 --device cuda --min-free-gib 50)
if [ ! -f "$OUT/token/manifest.json" ]; then
  say "token (episode-disjoint val)"
  CUDA_VISIBLE_DEVICES=$GPU $VENV -m nero_rlt.train_token --cache "$OUT/cache_train" \
    --validation-cache "$OUT/cache_val" --output "$OUT/token" "${TOKEN_ARGS[@]}" > "$OUT/token_train.log" 2>&1
fi
$VENV - "$OUT/token/manifest.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print("[overnight] val token:", {k: m.get(k) for k in ("best_step", "best_validation_loss", "export_gate")})
EOF
[ -d "$OUT/cache_all" ] || $VENV "$SRC/tools/merge_cache.py" "$OUT/cache_all" "$OUT/cache_train" "$OUT/cache_val"
if [ ! -f "$OUT/token_all/manifest.json" ]; then
  say "token_all (all episodes, in-sample gate)"
  CUDA_VISIBLE_DEVICES=$GPU $VENV -m nero_rlt.train_token --cache "$OUT/cache_all" --all-rows \
    --output "$OUT/token_all" "${TOKEN_ARGS[@]}" > "$OUT/token_all_train.log" 2>&1
fi
say "offline RLT with token_all"
GPU=$GPU RUN=offline_$BASE TOKEN=$OUT/token_all CFG=$CFG EXP=$EXP STEP=$STEP PORT=$PORT \
  REAL=$REAL "$SRC/serve/offline_rlt.sh"
say "ALL_DONE"
