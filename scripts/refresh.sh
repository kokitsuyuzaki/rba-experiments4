#!/usr/bin/env bash
# Regenerate everything downstream of the per-study results, in order, so that the tables, the figures,
# the two manuscripts and the built documents can never disagree about a number.
#
#   bash scripts/refresh.sh            # tables, figures, manuscripts, documents, consistency check
#   bash scripts/refresh.sh --no-docs  # stop before pandoc, for a quick look at the tables and figures
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/data/conda/envs/rba4-py/bin/python
cd "$ROOT"

echo "--- tables"
$PY scripts/screening/check_quotes.py
$PY scripts/statistics/foldmean.py
$PY scripts/statistics/aggregate.py
$PY scripts/statistics/analyse.py > /dev/null
$PY scripts/statistics/software.py
$PY scripts/statistics/stability.py
$PY scripts/manuscript/supplementary.py | tail -1

echo "--- figures"
for f in fig_design fig_overall fig_steps fig_factors fig_rankings fig_cases fig_simulation; do
  [ -f "scripts/visualization/$f.py" ] || continue
  PYTHONPATH=scripts $PY "scripts/visualization/$f.py" | tail -1
done

echo "--- manuscripts"
$PY scripts/manuscript/compose.py | tail -1

if [ "${1:-}" = "--no-docs" ]; then
  echo "--- stopping before the documents"; exit 0
fi

echo "--- documents"
bash scripts/manuscript/build_manuscript.sh > /dev/null
bash scripts/manuscript/build_manuscript_jp.sh > /dev/null

echo "--- final report"
$PY scripts/manuscript/final_report.py

echo "--- consistency"
$PY scripts/manuscript/check_numbers.py
