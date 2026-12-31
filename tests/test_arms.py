"""Every extra corrected arm a study runs must be named somewhere a reader can find it.

scripts/statistics/aggregate.py reads the conditions named exactly "A" and "B" and reports their difference,
so what a study calls "B" is what the audit reports as the correction effect. One study was found with a
preprocessing-only arm named "B" while the plan's fully corrected arm was named "B_nested": the table would
have recorded a 2.7-point difference beside a verdict derived from 8.4. The naming is therefore load-bearing.

This test cannot tell which arm is the plan's B — that is a property of the pipeline, not of the metrics file.
What it can do is refuse an arm that exists in the results and is explained nowhere, which is the state in
which such a mix-up survives. A study that runs extra corrected arms must say what each one is, in meta.yaml,
notes.md or the script that builds them.
"""
import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS = sorted((ROOT / "results/reproduction").glob("*_metrics.tsv"))


def extra_arms(path: Path) -> set:
    with path.open() as f:
        return {r["condition"] for r in csv.DictReader(f, delimiter="\t")
                if re.fullmatch(r"B_\w+", r.get("condition", ""))}


@pytest.mark.parametrize("metrics", METRICS, ids=lambda p: p.name.replace("_metrics.tsv", ""))
def test_every_extra_corrected_arm_is_explained(metrics):
    sid = metrics.name.replace("_metrics.tsv", "")
    arms = extra_arms(metrics)
    if not arms:
        return
    d = ROOT / "studies" / sid
    said = ""
    for name in ("meta.yaml", "notes.md", "run.py", "pipeline.py"):
        f = d / name
        if f.exists():
            said += f.read_text(errors="ignore")
    missing = sorted(a for a in arms if a not in said)
    assert not missing, (f"{sid} runs {', '.join(missing)} and explains them nowhere; name each arm in "
                         f"meta.yaml, notes.md or the script that builds it, and make sure the arm named "
                         f"plain 'B' is the plan's fully corrected one, because that is the one reported")
