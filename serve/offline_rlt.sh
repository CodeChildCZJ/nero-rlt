#!/bin/bash
# Offline RLT round on 175 (no robot, loopback only):
#   1) import reviewed DAgger labels + demo labels -> deferred spools (insert phase), once, shared by all bases
#   2) RLT service (frozen pi0.5 + RL token, --rl-phases insert) ingests the spools: VLA reference + token per window
#   3) stop the service, 4) offline bootstrap of the insert learner from its replay, 5) diagnostics report
#
#   GPU=0 RUN=offline_dag1_5999 TOKEN=$REAL/rlt/token/dag1_5999/token \
#     CFG=pi05_nero_b3_socket_v1_dag1 EXP=socket_v1_dag1_from15k_6k STEP=5999 PORT=18505 serve/offline_rlt.sh
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
: "${GPU:?}"; : "${RUN:?}"; : "${TOKEN:?}"; : "${CFG:?}"; : "${EXP:?}"; : "${STEP:?}"; : "${PORT:?}"
PROMPT=${PROMPT:-plug the white charger into the socket closest to the power cord}
PHASES=${PHASES:-insert}
SRC=$REAL/rlt/nero_rlt
OPY=$REAL/code/openpi-agilex/.venv/bin/python
TORCHSP=$REAL/code/nero_rlt_venv/lib/python3.11/site-packages   # torch 2.8 cu128 (sm_120) ahead of openpi's torch
IMPORT=$REAL/rlt/import
LOGS=$REAL/rlt/logs; mkdir -p "$LOGS" "$REAL/rlt/runs" "$REAL/tmp"
CKPT=$REAL/ckpt/$CFG/$EXP/$STEP
[ -d "$CKPT/params" ] || { echo "FATAL: no params in $CKPT" >&2; exit 1; }
[ -f "$TOKEN/manifest.json" ] || { echo "FATAL: no token manifest in $TOKEN" >&2; exit 1; }
grep -q '"untrained_smoke_only": true' "$TOKEN/manifest.json" && { echo "FATAL: smoke token" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 TMPDIR=$REAL/tmp
export XLA_PYTHON_CLIENT_MEM_FRACTION=${SERVE_MEM:-0.35}
export PYTHONPATH=$TORCHSP:$SRC
export PATH=$REAL/code/openpi-agilex/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$PATH
say() { echo "[offline_rlt $RUN $(date +%H:%M:%S)] $*"; }

# 1) import (once; shared). Labels: DAgger reviewed by a5, demos auto (all successful).
(
  flock 9
  if [ ! -f "$IMPORT/spools_base/.done" ]; then
    say "import -> $IMPORT/spools_base (phases $PHASES)"
    rm -rf "$IMPORT/spools_base"
    $OPY -m nero_rlt.import_runrecord demos "$REAL/data/raw/socket/v1" --out "$IMPORT/labels_demos.json"
    $OPY -m nero_rlt.import_runrecord spool --labels "$IMPORT/dag_s1_reviewed.json" \
      --run-root "$IMPORT/runrecords" --out "$IMPORT/spools_base" --phases "$PHASES"
    $OPY -m nero_rlt.import_runrecord spool --labels "$IMPORT/labels_demos.json" \
      --run-root "$REAL/data/raw/socket/v1" --out "$IMPORT/spools_base" --phases "$PHASES"
    touch "$IMPORT/spools_base/.done"
  fi
) 9>"$IMPORT/.import.lock"
SPOOLS=$IMPORT/spools_$RUN
[ -d "$SPOOLS" ] || cp -a "$IMPORT/spools_base" "$SPOOLS"

# 2) service: ingest only (loopback; never connected to a robot)
cd "$REAL/code/openpi-agilex"
say "service up on 127.0.0.1:$PORT gpu=$GPU ckpt=$CKPT token=$TOKEN"
$OPY -m nero_rlt.server --task socket --backend openpi --host 127.0.0.1 --port "$PORT" \
  --openpi-root "$REAL/code/openpi-agilex" --checkpoint "$CKPT" --checkpoint-id "${CFG#pi05_nero_b3_}_$STEP" \
  --config "${CFG}_serve" --prompt "$PROMPT" --token-checkpoint "$TOKEN" --run-root "$REAL/rlt/runs/$RUN" \
  --rl-phases insert --min-free-gib 50 >"$LOGS/${RUN}_server.log" 2>&1 &
SERVER=$!
trap 'kill -TERM $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  kill -0 $SERVER 2>/dev/null || { say "service died"; tail -30 "$LOGS/${RUN}_server.log"; exit 1; }
  $OPY - "$PORT" <<'EOF' >/dev/null 2>&1 && break
import sys
from nero_rlt.transport import RemoteRLTTransport
RemoteRLTTransport(f"ws://127.0.0.1:{sys.argv[1]}", "raw", 85).request({"command": "metadata"})
EOF
  sleep 10
done
say "service ready; uploading $SPOOLS"
$OPY -m nero_rlt.replay_spool --runs-root "$SPOOLS" --endpoint "ws://127.0.0.1:$PORT" --idle-exit-seconds 90 \
  >"$LOGS/${RUN}_upload.log" 2>&1
$OPY - "$SPOOLS" <<'EOF'
import json, sys, pathlib, collections
c = collections.Counter(json.loads(p.read_text())["state"] for p in pathlib.Path(sys.argv[1]).glob("*/*/remote_replay_progress.json"))
print("[offline_rlt] upload progress states:", dict(c))
EOF

# 3) stop the service (SIGTERM = graceful save (background jobs ignore SIGINT))
kill -TERM $SERVER; wait $SERVER || true; trap - EXIT
say "service stopped"

# 4) tuning run: stratified episode-level holdout (1/4), val metrics every 2000 steps; learner untouched.
#    The final all-data bootstrap is a separate step once settings are chosen:
#      $OPY $SRC/tools/offline_bootstrap.py $REAL/rlt/runs/$RUN --phase insert --final [--set beta=...]
#      $OPY $SRC/tools/bootstrap_report.py $REAL/rlt/runs/$RUN/insert --out $REAL/rlt/runs/$RUN/insert_report.json
$OPY "$SRC/tools/offline_bootstrap.py" "$REAL/rlt/runs/$RUN" --phase insert --holdout 4 --tag default   ${TUNE_ARGS:-} 2>&1 | tee "$LOGS/${RUN}_tune_default.log"
say "ALL_DONE"
