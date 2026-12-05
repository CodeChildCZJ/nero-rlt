#!/bin/bash
# Resume offline_rlt.sh after its uploader was replaced: upload with the running service, stop it, tune.
#   SERVER_PID=... RUN=offline_dag1_5999 PORT=18505 GPU=0 serve/continue_ingest.sh
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
: "${SERVER_PID:?}"; : "${RUN:?}"; : "${PORT:?}"; : "${GPU:?}"
SRC=$REAL/rlt/nero_rlt
OPY=$REAL/code/openpi-agilex/.venv/bin/python
export PYTHONPATH=$REAL/code/nero_rlt_venv/lib/python3.11/site-packages:$SRC CUDA_VISIBLE_DEVICES=$GPU TMPDIR=$REAL/tmp
SPOOLS=$REAL/rlt/import/spools_$RUN
LOGS=$REAL/rlt/logs
say() { echo "[continue $RUN $(date +%H:%M:%S)] $*"; }
say "uploading $SPOOLS"
$OPY -m nero_rlt.replay_spool --runs-root "$SPOOLS" --endpoint "ws://127.0.0.1:$PORT" --idle-exit-seconds 90 \
  >>"$LOGS/${RUN}_upload.log" 2>&1
$OPY - "$SPOOLS" <<'EOF'
import json, sys, pathlib, collections
c = collections.Counter(json.loads(p.read_text()).get("state") for p in pathlib.Path(sys.argv[1]).glob("*/*/remote_replay_progress.json"))
print("[continue] upload progress states:", dict(c))
EOF
kill -TERM "$SERVER_PID"
while kill -0 "$SERVER_PID" 2>/dev/null; do sleep 2; done
say "service stopped; replay episodes: $(ls $REAL/rlt/runs/$RUN/insert/replay/*.npz | wc -l)"
$OPY "$SRC/tools/offline_bootstrap.py" "$REAL/rlt/runs/$RUN" --phase insert --holdout 4 --tag default \
  ${TUNE_ARGS:-} 2>&1 | tee "$LOGS/${RUN}_tune_default.log"
say "ALL_DONE"
