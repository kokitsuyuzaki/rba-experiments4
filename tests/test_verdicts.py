"""Re-applying the plan's conclusion rule to the aggregated tables must not contradict a recorded verdict.

Each paper's verdict is adjudicated in its own study file, by the rule in docs/analysis_plan.md applied in the
clause order the plan sets. scripts/statistics/analyse.py reapplies as much of that rule as the aggregated
tables can carry and reports any verdict it cannot account for. Two kinds of mismatch exist and only one is
allowed: a verdict recorded EARLIER in the clause order than these tables imply may rest on a clause the
tables do not hold (an interval's width, a comparator overtaking, a distance from chance), but only if the
study says WHICH clause. Anything else is a contradiction between the record and the rule, and two verdicts
in this audit were found resting on grounds the plan does not provide before this check existed.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_recorded_verdict_contradicts_the_plan():
    f = ROOT / "results/tables/summary.json"
    if not f.exists():
        return                       # nothing aggregated yet; scripts/refresh.sh builds it
    audit = json.loads(f.read_text()).get("conclusion_audit") or {}
    bad = [a for a in audit.get("flagged", []) if a.get("kind") == "contradiction"]
    assert not bad, "\n".join(
        f"{a['study_id']}: recorded {a['recorded']}, the tables imply {a['implied_by_rule']}" for a in bad)
