"""The contract every study folder must satisfy, so the aggregate tables cannot be built from half-filled records."""
import sys
from pathlib import Path
import pandas as pd, pytest, yaml
ROOT = Path(__file__).resolve().parents[1]
METAS = sorted(ROOT.glob("studies/*/meta.yaml"))
LEAK = {"L1", "L2", "L3", "L4", "L5", "L6", "L7"}
EVID = {"E1", "E2", "E3", "E4", "E5", "E6"}
REASONS = {"DATA_NONPUBLIC", "DATA_REQUEST", "DATA_LINK_DEAD", "LABEL_MISSING", "RAW_MISSING", "CODE_MISSING",
           "ENV_FAIL", "METHOD_UNDERSPECIFIED", "LEAK_UNCERTAIN", "LEAK_ABSENT", "NO_OOS_EXTENSION", "COMPUTE",
           "NO_CV_METRIC", "OTHER"}

@pytest.mark.parametrize("f", METAS, ids=[f.parent.name for f in METAS])
def test_metadata_is_complete(f):
    m = yaml.safe_load(open(f)); sid = f.parent.name
    assert m.get("study_id") == sid and m.get("doi"), sid
    lk = m.get("leakage") or {}
    assert set(lk.get("classes") or []) <= LEAK, lk.get("classes")
    assert lk.get("evidence_level") in EVID, lk.get("evidence_level")
    if lk.get("evidence_level") in {"E1", "E2", "E3"}:
        q = lk.get("quotes") or []
        assert q and all(str(x.get("text", "")).strip() for x in q), f"{sid}: a leak claim needs a quotation"
    if (m.get("reproduction") or {}).get("reason_code"):
        assert m["reproduction"]["reason_code"] in REASONS, m["reproduction"]["reason_code"]

@pytest.mark.parametrize("f", METAS, ids=[f.parent.name for f in METAS])
def test_results_match_the_declared_primary(f):
    sid = f.parent.name; p = ROOT / f"results/reproduction/{sid}_metrics.tsv"
    if not p.exists(): pytest.skip("no results yet")
    t = pd.read_csv(p, sep="\t")
    assert {"study_id", "dataset", "model", "condition", "seed", "metric", "value"} <= set(t.columns)
    assert set(t.study_id) == {sid}
    assert {"A", "B"} <= set(t.condition), f"{sid}: both the published order and the corrected run must be present"
    pr = (yaml.safe_load(open(f)).get("primary") or {})
    if pr.get("metric"): assert pr["metric"] in set(t.metric), f"{sid}: the declared primary metric is not in the results"
    for (ds, mod, metric), g in t.groupby(["dataset", "model", "metric"]):
        n = g.groupby("condition").seed.nunique()
        assert n.get("A") == n.get("B"), f"{sid}/{ds}/{mod}/{metric}: A and B must use the same seeds"

@pytest.mark.parametrize("f", METAS, ids=[f.parent.name for f in METAS])
def test_predictions_cover_the_same_samples(f):
    sid = f.parent.name
    p = ROOT / f"results/predictions/{sid}.tsv.gz"
    if not p.exists(): pytest.skip("no predictions yet")
    d = pd.read_csv(p, sep="\t")
    for seed, g in d.groupby("seed"):
        s = {c: set(map(str, h["sample"])) for c, h in g.groupby("condition")}
        if {"A", "B"} <= set(s): assert s["A"] == s["B"], f"{sid}: seed {seed} evaluates different samples in A and B"
