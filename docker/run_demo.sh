#!/usr/bin/env bash
# Headless TreeLoc demo: runs the paper's evaluation on the bundled oxford_single_evo
# sequence and checks that the summary was produced with non-trivial retrieval/pose recall.
# Env: TREELOC_ROOT (default /treeloc), TREELOC_DATA (default $TREELOC_ROOT/oxford_single_evo),
#      TREELOC_CONFIG (default $TREELOC_ROOT/config/default.yaml),
#      TREELOC_MIN_RECALL (default 0.5), TREELOC_OUT (output dir, default: a mktemp dir).
set -uo pipefail

ROOT="${TREELOC_ROOT:-/treeloc}"
DATA="${TREELOC_DATA:-$ROOT/oxford_single_evo}"
CONFIG="${TREELOC_CONFIG:-$ROOT/config/default.yaml}"
MIN_RECALL="${TREELOC_MIN_RECALL:-0.5}"
OUT="${TREELOC_OUT:-$(mktemp -d)}"
LOG="$OUT/treeloc_output.txt"

echo "[demo] dataset: $DATA"
echo "[demo] config:  $CONFIG"
echo "[demo] OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"

start=$(date +%s)
"$ROOT/build/tree_localization_main" "$DATA" "$CONFIG" | tee "$LOG"
rc=${PIPESTATUS[0]}
end=$(date +%s)
echo "[demo] exit code $rc, wall time $((end - start)) s, output in $LOG"

recall=$(sed -n 's/^Recall@1: \([0-9.]*\).*/\1/p' "$LOG" | head -n1)
succ6=$(sed -n 's/^Success_6dof: \([0-9.]*\).*/\1/p' "$LOG" | head -n1)
total=$(sed -n 's/^Total Evaluated: \([0-9]*\).*/\1/p' "$LOG" | head -n1)

if [ "$rc" -eq 0 ] && [ -n "$recall" ] && [ -n "$total" ] && [ "$total" -gt 0 ] \
   && awk -v r="$recall" -v m="$MIN_RECALL" 'BEGIN { exit !(r >= m) }'; then
    echo "[demo] RESULT: PASS (queries=$total, Recall@1=$recall, Success_6dof=${succ6:-?}, threshold $MIN_RECALL)"
    exit 0
fi
echo "[demo] RESULT: FAIL (rc=$rc, queries=${total:-?}, Recall@1=${recall:-?}, threshold $MIN_RECALL)"
exit 1
