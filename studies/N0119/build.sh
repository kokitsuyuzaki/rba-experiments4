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

step background
if [ ! -f "$D/bg_complete" ]; then
  for w in 1 2 3 4; do $RS studies/N0119/rma.R bg "$w" 4 > "logs/N0119_bg$w.log" 2>&1 & done
  wait
  $PY -I - <<'CHK'
import numpy as np, pandas as pd, pathlib
D = pathlib.Path("/data/rba4/processed/N0119")
S = pd.read_csv(D / "samples.csv")
bad = [g for g in S.gsm if not (D / "bg" / f"{g}.f32").exists()
       or (D / "bg" / f"{g}.f32").stat().st_size != 4 * 3579193]
assert not bad, f"{len(bad)} arrays missing after background correction: {bad[:5]}"
flat = [g for g in S.gsm if float(np.fromfile(D / "bg" / f"{g}.f32", np.float32)[::1000].max()) == 0.0]
assert not flat, f"{len(flat)} background-corrected arrays are all zero: {flat[:5]}"
(D / "bg_complete").write_text("735\n")
print("all 735 arrays background-corrected and non-zero")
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
  step "median polish $nm"
  if [ ! -f "$D/expr_${nm}.npy" ]; then
    for w in 1 2 3 4; do $PY -I studies/N0119/rma.py mp "$nm" "$w" 4 > "logs/N0119_mp_${nm}_$w.log" 2>&1 & done
    wait
    $PY -I studies/N0119/rma.py join "$nm" 4
  fi
done
rm -f "$D"/pm_qn_all.f32 "$D"/pm_qn_train.f32
step done
ls -la "$D"/expr_*.npy
