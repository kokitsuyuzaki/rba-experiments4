#!/bin/bash
# N0119: the whole RMA build, from the per-array PM vectors to the two gene-level matrices.
# Run after read_cel.R has written all 735 /data/rba4/processed/N0119/pm/<GSM>.f32 files.
#   bash studies/N0119/build.sh
# Every stage is skipped if its output is already there, so the script can be rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/conda/envs/rba4-py/bin/python
RS=/data/conda/envs/rba4-r/bin/Rscript
D=/data/rba4/processed/N0119

step () { echo "=== $* ($(date +%H:%M:%S))"; }

step assemble
[ -f "$D/pm_array.f32" ] || $PY -I studies/N0119/prepare.py assemble
step background
if [ ! -f "$D/bg_complete" ]; then
  for w in 1 2 3 4; do $RS studies/N0119/rma.R bg "$w" 4 > "logs/N0119_bg$w.log" 2>&1 & done
  wait
  $PY -I - <<'CHK'
import numpy as np, pathlib
D = pathlib.Path("/data/rba4/processed/N0119")
done = sorted({int(x) for f in D.glob("bg_done_*.txt") for x in f.read_text().split()})
assert done == list(range(1, 736)), f"only {len(done)} of 735 arrays background-corrected"
(D / "bg_complete").write_text("735\n")
print("all 735 arrays background-corrected")
CHK
fi
step targets
[ -f "$D/target_train.f32" ] || $PY -I studies/N0119/rma.py target
step quantile
if [ ! -f "$D/qn_complete" ]; then
  $PY -I studies/N0119/rma.py alloc
  for w in 1 2 3 4; do $PY -I studies/N0119/rma.py qn "$w" 4 > "logs/N0119_qn$w.log" 2>&1 & done
  wait
  [ "$(cat "$D"/qn_done_*.txt | awk '{s+=$1} END {print s}')" = "735" ] || { echo "quantile pass incomplete"; exit 1; }
  touch "$D/qn_complete"
fi
for nm in all train; do
  step "transpose $nm";       [ -f "$D/pm_qn_${nm}_probe.f32" ] || $PY -I studies/N0119/rma.py t  "$nm"
  step "median polish $nm";   [ -f "$D/expr_${nm}.npy" ]        || $PY -I studies/N0119/rma.py mp "$nm"
  rm -f "$D/pm_qn_${nm}_probe.f32"                           # 10.5 GB of intermediates per set
done
rm -f "$D"/pm_qn_all.f32 "$D"/pm_qn_train.f32
step done
ls -la "$D"/expr_*.npy
