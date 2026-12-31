#!/bin/bash
# N0119: the whole RMA build, from the per-array PM vectors to the two gene-level matrices.
# Run after read_cel.R has written all 735 /data/rba4/processed/N0119/pm/<GSM>.f32 files.
#   bash studies/N0119/build.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/conda/envs/rba4-py/bin/python
RS=/data/conda/envs/rba4-r/bin/Rscript
D=/data/rba4/processed/N0119

step () { echo "=== $* ($(date +%H:%M:%S))"; }

step assemble
[ -f "$D/pm_array.f32" ] || $PY -I studies/N0119/prepare.py assemble
step group
[ -f "$D/group_r.bin" ] || $PY -I studies/N0119/transpose.py group
step background
[ -f "$D/target_train.f32" ] || $RS studies/N0119/rma.R bg
step quantile
[ -f "$D/pm_qn_train.f32" ] || $RS studies/N0119/rma.R qn
for nm in all train; do
  step "transpose $nm"
  [ -f "$D/pm_qn_${nm}_probe.f32" ] || $PY -I studies/N0119/transpose.py t "$nm"
  step "median polish $nm"
  [ -f "$D/fit_${nm}.f32" ] || $RS studies/N0119/rma.R mp "$nm"
  step "extend $nm"
  [ -f "$D/expr_${nm}.npy" ] || $PY -I studies/N0119/transpose.py extend "$nm"
done
step done
ls -la "$D"/expr_*.npy
