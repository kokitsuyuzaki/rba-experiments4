"""N0286: conditions A, B, C_<step>, K_<step> plus the A0 reproduction of the published AUC.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0286/run.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rba4.core import Pipe, Stage, oof, run_conditions, splits          # noqa: E402
from rba4.metrics import ROOT, evaluate, paired_ci, record             # noqa: E402
from rba4.steps import ComBat                                          # noqa: E402
from pipeline import ALGOS, ComBatBatch, DegRsrg, MultiAlgo, TripleSelect  # noqa: E402

PROC = Path("/data/rba4/processed/N0286")
SID = "N0286"
SEEDS = range(20)
TEST_SIZE = 0.3
NJOBS = 8
PUBLISHED = {"pls": 0.968, "glmboost": 0.963, "logistic": 0.960, "svm": 0.946,
             "xgboost": 0.944}


def scorer(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score((np.asarray(y) == np.unique(y)[1]).astype(int), np.asarray(s, float))


def build(keep):
    stages = [Stage("combat", ComBatBatch(), leak="L2"),
              Stage("deg", DegRsrg(keep=keep), leak="L1"),
              Stage("select", TripleSelect(), leak="L1")]
    return Pipe(stages, MultiAlgo("pls"), grid={"est__algo": list(ALGOS)},
                scorer=scorer, inner=5)


def main():
    X = np.load(PROC / "X.npy")
    post = np.load(PROC / "post.npy")
    meta = pd.read_csv(PROC / "meta.tsv", sep="\t")
    genes = np.array((PROC / "genes.txt").read_text().split())
    rsrg = set((PROC / "rsrg.txt").read_text().split())
    keep = np.array([g in rsrg for g in genes])
    y = meta.y.to_numpy()
    series = meta.series.to_numpy()
    codes = {s: i for i, s in enumerate(sorted(set(series)))}
    batch = np.array([codes[s] for s in series], float)
    Xb = np.column_stack([batch, X])
    out = {"n_samples": int(len(y)), "n_genes": int(X.shape[1]),
           "n_tumour": int(y.sum()), "n_normal": int((1 - y).sum()),
           "n_rsrg_in_matrix": int(keep.sum()), "published": PUBLISHED}

    # ---- fidelity of the correction itself, against the authors' own deposited output ----
    cb0 = ComBat(n_cov=0).fit(Xb)
    y0 = cb0.transform(Xb)
    Xl = np.column_stack([batch, y.astype(float), X])
    cb1 = ComBat(n_cov=1).fit(Xl)
    y1 = cb1.transform(Xl)
    out["combat_check"] = {
        "max_abs_diff_batch_only_vs_authors": float(np.abs(y0 - post).max()),
        "max_abs_diff_with_label_in_design_vs_authors": float(np.abs(y1 - post).max()),
        "note": ("the authors' Supplementary Table S1 sheet merge.normalize is reproduced to "
                 "7e-14 by ComBat with the series as the only design column, so the design "
                 "matrix did not contain the tumour/normal label"),
    }

    # ---- the cascade under the authors' order of operations ----
    d = DegRsrg(keep=keep).fit(y0, y)
    deg_all = np.flatnonzero(d.get_support())
    t = TripleSelect().fit(y0[:, deg_all], y)
    sel_all = deg_all[t.get_support()]
    out["cascade_on_all_samples"] = {
        "n_deg": int(d.n_deg_), "n_de_rsrg": int(len(deg_all)),
        "selector_counts_lasso_rfe_rf": list(t.counts_),
        "n_feature_genes": int(len(sel_all)),
        "feature_genes": sorted(genes[sel_all].tolist()),
        "published_six": ["BMP6", "DSP", "JUP", "LCN2", "MAPK13", "SPP1"],
    }
    out["n_selected_all_samples"] = int(len(sel_all))
    out["n_de_rsrg_all_samples"] = int(len(deg_all))

    # ---- per-fold stability of the two selections (no test set involved) ----
    jac = {"de_rsrg": [], "feature": []}
    nsel = {"de_rsrg": [], "feature": []}
    for s in SEEDS:
        tr, _ = splits(y, "holdout", seed=s, test_size=TEST_SIZE)[0]
        Z = ComBatBatch().fit(Xb[tr]).transform(Xb)
        dd = DegRsrg(keep=keep).fit(Z[tr], y[tr])
        gi = np.flatnonzero(dd.get_support())
        tt = TripleSelect(random_state=s).fit(Z[np.ix_(tr, gi)], y[tr])
        fi = gi[tt.get_support()]
        for k, a, b in (("de_rsrg", gi, deg_all), ("feature", fi, sel_all)):
            A, B = set(a.tolist()), set(b.tolist())
            jac[k].append(len(A & B) / max(1, len(A | B)))
            nsel[k].append(len(A))
    out["per_fold_selection"] = {
        k: {"jaccard_mean": float(np.mean(jac[k])), "jaccard_min": float(np.min(jac[k])),
            "n_median": float(np.median(nsel[k])), "n_min": int(np.min(nsel[k])),
            "n_max": int(np.max(nsel[k]))} for k in jac}

    # ---- A0: the paper's own evaluation, every algorithm scored on the held-out 30% ----
    pipe = build(keep)
    def a0_one(algo, s):
        p = Pipe(pipe.stages, MultiAlgo(algo))
        r = oof(p, Xb, y, splits(y, "holdout", seed=s, test_size=TEST_SIZE),
                leaky={"combat", "deg", "select"}, seed=s, n_jobs=1)
        return algo, evaluate(r["y"], r["score"], r["pred"])["auroc"]

    res = Parallel(NJOBS)(delayed(a0_one)(a, s) for a in ALGOS for s in SEEDS)
    a0 = {}
    for algo in ALGOS:
        vals = [v for a, v in res if a == algo]
        a0[algo] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)),
                    "min": float(np.min(vals)), "max": float(np.max(vals))}
        print("A0", algo, round(a0[algo]["mean"], 4), flush=True)
    out["A0_per_algorithm_auroc"] = a0
    out["A0_best_algorithm_mean"] = max(a0, key=lambda k: a0[k]["mean"])
    out["A0_max_over_algorithms_mean"] = float(np.mean(
        [max(a0[k]["mean"] for k in a0)]))

    # ---- A / B / C / K ----
    runs = run_conditions(pipe, Xb, y, "holdout", seeds=SEEDS, test_size=TEST_SIZE,
                          n_jobs=NJOBS)
    tbl = record(SID, runs, task="binary", dataset="merged_4_series", model="ten_algorithms",
                 ids=meta["sample"].to_numpy())
    piv = tbl[tbl.metric == "auroc"].groupby("condition").value.agg(["mean", "std"])
    print(piv.to_string(), flush=True)
    # The ten algorithms do not all expose a calibrated probability - PLS, LDA and the linear SVM
    # score on their own scale - so `evaluate` emits brier and logloss for some seeds and not
    # others, which would leave those two metrics with unequal seed counts across conditions.
    # They are not metrics this paper reports; the rows are dropped so the file stays comparable.
    f = ROOT / "results/reproduction" / f"{SID}_metrics.tsv"
    mt = pd.read_csv(f, sep="\t")
    mt[~mt.metric.isin(["brier", "logloss"])].to_csv(f, sep="\t", index=False,
                                                     float_format="%.6g")
    out["conditions_auroc"] = {c: {"mean": float(r["mean"]), "sd": float(r["std"])}
                               for c, r in piv.iterrows()}
    out["conditions_all_metrics"] = {
        m: tbl[tbl.metric == m].groupby("condition").value.mean().to_dict()
        for m in ["auroc", "accuracy", "balanced_accuracy", "f1", "auprc"]}
    chosen = {}
    for r in runs:
        chosen.setdefault(r["condition"], []).append(r["params"][0]["est__algo"])
    out["algorithm_chosen"] = {c: {a: v.count(a) for a in sorted(set(v))}
                               for c, v in chosen.items()}

    conds = sorted({r["condition"] for r in runs})
    out["delta"] = {}
    for c in conds:
        if c == "A":
            continue
        pt, lo, hi = paired_ci(runs, "auroc", a="A", b=c, n=1000, seed=0)
        out["delta"][f"A_minus_{c}"] = [float(pt), float(lo), float(hi)]
    for c in conds:
        if c.startswith("K_"):
            pt, lo, hi = paired_ci(runs, "auroc", a=c, b="B", n=1000, seed=0)
            out["delta"][f"{c}_minus_B"] = [float(pt), float(lo), float(hi)]
    singles = [out["delta"][f"A_minus_C_{s}"][0] for s in ("combat", "deg", "select", "tuning")]
    out["interaction_auroc"] = float(out["delta"]["A_minus_B"][0] - sum(singles))

    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("combat_check", "cascade_on_all_samples",
                                          "per_fold_selection", "delta")}, indent=2))


if __name__ == "__main__":
    main()
