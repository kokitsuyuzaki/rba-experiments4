"""Collect the per-study results into the tables the manuscript draws from."""
import csv, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rba4.metrics import HIGHER, delta, ROOT
FAMILY = {"auroc": "auroc", "auprc": "auroc", "accuracy": "accuracy", "balanced_accuracy": "accuracy", "f1": "accuracy",
          "f1_macro": "accuracy", "mcc": "accuracy", "sensitivity": "accuracy", "specificity": "accuracy",
          "cindex": "cindex", "r2": "correlation", "pearson": "correlation", "spearman": "correlation",
          "rmse": "error", "mae": "error", "brier": "error", "logloss": "error", "ibs": "error"}

def studies():
    for f in sorted(ROOT.glob("studies/*/meta.yaml")):
        try: m = yaml.safe_load(open(f))
        except yaml.YAMLError as e:
            print(f"skipped {f}: {type(e).__name__}"); continue
        if not isinstance(m, dict): print(f"skipped {f}: not a mapping"); continue
        m["dir"] = f.parent; yield m

def main():
    meta_rows, prim, abl = [], [], []
    for m in studies():
        sid = m["study_id"]; p = ROOT / f"results/reproduction/{sid}_metrics.tsv"
        lk = m.get("leakage", {}) or {}; pr = m.get("primary", {}) or {}; rp = m.get("reproduction", {}) or {}
        meta_rows.append(dict(study_id=sid, doi=m.get("doi", ""), year=m.get("year", ""), field=m.get("field", ""),
                              journal=m.get("journal", ""), leak_classes="+".join(lk.get("classes", []) or []),
                              evidence=lk.get("evidence_level", ""), n_samples=(m.get("data") or {}).get("n_samples", ""),
                              n_features=(m.get("data") or {}).get("n_features", ""), cv=(m.get("pipeline") or {}).get("cv", ""),
                              model=pr.get("model", ""), metric=pr.get("metric", ""), published=pr.get("published_value", ""),
                              claim_type=pr.get("claim_type", ""), fidelity=rp.get("fidelity", ""), has_results=p.exists()))
        if not p.exists(): continue
        t = pd.read_csv(p, sep="\t")
        for (ds, mod, metric), g in t.groupby(["dataset", "model", "metric"], dropna=False):
            v = g.groupby("condition")["value"].mean()
            if not {"A", "B"} <= set(v.index): continue
            row = dict(study_id=sid, dataset=ds, model=mod, metric=metric, family=FAMILY.get(metric, "other"),
                       A=v["A"], B=v["B"], delta=delta(metric, v["A"], v["B"]), n_seeds=g.seed.nunique(),
                       is_primary=int(metric == pr.get("metric") and mod == pr.get("model", mod)))
            prim.append(row)
            for c in v.index:
                if c.startswith(("C_", "K_")):
                    abl.append(dict(study_id=sid, dataset=ds, model=mod, metric=metric, condition=c, value=v[c],
                                    delta_from_A=delta(metric, v["A"], v[c]), delta_to_B=delta(metric, v[c], v["B"])))
    T = ROOT / "results/tables"; T.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).to_csv(T / "studies.tsv", sep="\t", index=False)
    P = pd.DataFrame(prim); P.to_csv(T / "performance.tsv", sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(abl).to_csv(T / "ablation.tsv", sep="\t", index=False, float_format="%.6g")
    print(f"studies: {len(meta_rows)}, with results: {sum(r['has_results'] for r in meta_rows)}, "
          f"comparisons: {len(P)}, ablation rows: {len(abl)}")
main()
