#!/bin/bash
# Offline tuning sweep on 175: BETAS="30 100" STEPS=12000 PREFIX=e serve/sweep.sh [extra offline_bootstrap args]
set -euo pipefail
REAL=${REAL:-$HOME/AutoResearch/harness/real}
OPY=$REAL/code/openpi-agilex/.venv/bin/python
export PYTHONPATH=$REAL/code/nero_rlt_venv/lib/python3.11/site-packages:$REAL/rlt/nero_rlt TMPDIR=$REAL/tmp
for b in ${BASES:-dag1_5999:0 v1_29999:1}; do
  base=${b%:*}; gpu=${b#*:}
  for beta in ${BETAS:?}; do
    tag=${PREFIX:-e}_b$beta${SUFFIX:-}
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup $OPY "$REAL/rlt/nero_rlt/tools/offline_bootstrap.py" \
      "$REAL/rlt/runs/offline_$base" --phase insert --steps "${STEPS:-12000}" --eval-every "${EVAL:-1000}" \
      --tag "$tag" --set "beta=$beta" "$@" > "$REAL/rlt/logs/offline_${base}_$tag.log" 2>&1 < /dev/null &
  done
done
