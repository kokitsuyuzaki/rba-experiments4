"""P0417: reproduce the published comparison from the authors' own released predictions (A0, fidelity F1) and
measure the one leaking step that is computable from them.

The suspected leak -- supervised pre-filtering of the omics blocks before cross-validation -- is absent: both the
text and the released code select the 2500 variables inside each training set (see meta.yaml). The steps that *were*
fitted on all samples (kNN imputation of the clinical block, the expression filters and the voom/TMM normalisation)
cannot be moved inside the folds, because the pre-processed matrices are only available from the authors on request.
What can be audited exactly is the other disclosed deviation: the data set PRAD was dropped *after* its results had
been seen, and that choice is part of the reported performance comparison (L6).

Writes results/reproduction/P0417_metrics.tsv and results/predictions/P0417*.tsv.gz.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import save_predictions
from rba4.metrics import cindex

D = Path("/data/rba4/processed/P0417")
# the ten methods of Fig. 1 / Fig. 3, in the paper's order
TEN = ["RSF", "VarProb", "SplitWeights", "BlockVarSel", "RandomBlock", "BlockForest", "Boost", "Lasso", "IPFLasso", "priorityLasso"]
VARIANTS = ["VarProb", "SplitWeights", "BlockVarSel", "RandomBlock", "BlockForest"]
FOURBLOCK = ["CESC", "GBM", "READ"]          # data sets with only four of the five blocks

PUBLISHED = {
    "multiomics": {
        "mean_ranks": {"BlockForest": 2.95, "RandomBlock": 3.55, "RSF": 5.45, "IPFLasso": 5.45, "Boost": 5.6,
                       "BlockVarSel": 5.85, "VarProb": 6.1, "Lasso": 6.45, "SplitWeights": 6.55, "priorityLasso": 7.05},
        "holm_p": {"VarProb": 1.000, "SplitWeights": 1.000, "BlockVarSel": 1.000, "RandomBlock": 0.056, "BlockForest": 0.027},
        "median_rank_blockforest": 2.5,
        "prad_mean_cindex": {"RSF": 0.584, "BlockVarSel": 0.545, "BlockForest": 0.522, "SplitWeights": 0.504,
                             "RandomBlock": 0.502, "Boost": 0.500, "VarProb": 0.467, "priorityLasso": 0.39, "IPFLasso": 0.377},
        "n_better_than_rsf": {"BlockForest": 14, "RandomBlock": 14},
    },
    "twoblocks": {
        "mean_ranks": {"BlockForest": 2.65, "VarProb": 4.10, "RandomBlock": 4.35, "BlockVarSel": 4.70,
                       "priorityLasso": 5.40, "RSF": 6.05, "SplitWeights": 6.20, "IPFLasso": 6.65, "Boost": 6.75, "Lasso": 8.15},
        "holm_p": {"VarProb": 0.019, "SplitWeights": 0.238, "BlockVarSel": 0.026, "RandomBlock": 0.019, "BlockForest": 0.01},
        "median_rank_blockforest": 2.0,
        "n_better_than_rsf": {"BlockForest": 17, "VarProb": 14},
    },
    "twoblocks_mutation": {"holm_p": {"BlockForest": 0.003}},
}

d = pd.read_csv(D / "predictions.tsv.gz", sep="\t")
assert not d.duplicated(["analysis", "dataset", "method", "cvind", "fold", "time", "status", "risk"]).all()


def fold_cindex(g):
    """The authors' rule: survcomp's Harrell C index, 0.5 when every prediction is identical."""
    if g.risk.nunique() == 1:
        return 0.5
    try:
        return cindex(g.time.values, g.status.values, g.risk.values)
    except Exception:
        return np.nan


per_fold = (d.groupby(["analysis", "dataset", "method", "cvind", "fold"]).apply(fold_cindex, include_groups=False)
            .rename("cindex").reset_index())
# "First, we calculated the C index on the left out fold in each iteration ... and, second, took the average"
per_rep = per_fold.groupby(["analysis", "dataset", "method", "cvind"], as_index=False).cindex.mean()
per_ds = per_rep.groupby(["analysis", "dataset", "method"], as_index=False).cindex.mean()
# plan section 6: keep the pooled out-of-fold value as well
pooled = (d.groupby(["analysis", "dataset", "method", "cvind"]).apply(fold_cindex, include_groups=False)
          .rename("cindex").reset_index().groupby(["analysis", "dataset", "method"], as_index=False).cindex.mean())


def wide(analysis, table, datasets=None):
    w = table[table.analysis == analysis].pivot(index="dataset", columns="method", values="cindex")
    w = w[[m for m in TEN if m in w.columns]]
    return w.loc[[x for x in w.index if datasets is None or x in datasets]]


def stats_of(w):
    r = w.rank(axis=1, ascending=False)
    out = {"n_datasets": int(len(w)), "mean_cindex": w.mean().round(4).to_dict(),
           "median_cindex": w.median().round(4).to_dict(), "mean_ranks": r.mean().round(2).to_dict(),
           "median_ranks": r.median().round(2).to_dict()}
    ps = {m: float(stats.ttest_rel(w[m], w["RSF"], alternative="greater").pvalue) for m in VARIANTS if m in w}
    k = list(ps); raw = np.array([ps[m] for m in k])
    o = np.argsort(raw); adj = np.maximum.accumulate((raw[o] * (len(raw) - np.arange(len(raw)))).clip(max=1))
    h = np.empty(len(raw)); h[o] = adj
    out["raw_p"] = {m: round(ps[m], 4) for m in k}
    out["holm_p"] = {m: round(float(x), 3) for m, x in zip(k, h)}
    out["n_better_than_rsf"] = {m: int((w[m] > w["RSF"]).sum()) for m in VARIANTS if m in w}
    out["mean_diff_vs_rsf"] = {m: round(float((w[m] - w["RSF"]).mean()), 4) for m in VARIANTS if m in w}
    return out


res = {}
for an in ["multiomics", "twoblocks", "twoblocks_mutation"]:
    w_all = wide(an, per_ds)
    w_pub = w_all.drop(index=["PRAD"], errors="ignore")                      # the paper's 20 data sets
    e = {}
    # A: the published order -- PRAD removed after its results were seen.  B: every data set kept.
    e["A_published_20"] = stats_of(w_pub)
    e["B_all_21"] = stats_of(w_all)
    e["A_pooled_oof_20"] = stats_of(wide(an, pooled).drop(index=["PRAD"], errors="ignore"))
    if an == "multiomics":
        e["sens_without_4block_datasets"] = stats_of(w_pub.drop(index=FOURBLOCK, errors="ignore"))
        e["prad_mean_cindex"] = w_all.loc["PRAD"].round(3).dropna().to_dict() if "PRAD" in w_all.index else {}
    e["published"] = PUBLISHED[an]
    bf = ("BlockForest", "RSF")
    e["L6_dataset_exclusion"] = {
        "holm_p_BlockForest": [e["A_published_20"]["holm_p"].get("BlockForest"), e["B_all_21"]["holm_p"].get("BlockForest")],
        "mean_diff_BlockForest_minus_RSF": [e["A_published_20"]["mean_diff_vs_rsf"].get("BlockForest"),
                                            e["B_all_21"]["mean_diff_vs_rsf"].get("BlockForest")],
        "mean_rank_BlockForest": [e["A_published_20"]["mean_ranks"].get("BlockForest"), e["B_all_21"]["mean_ranks"].get("BlockForest")],
    }
    # paired bootstrap over data sets of the BlockForest - RSF difference, with and without PRAD
    for tag, w in [("A_published_20", w_pub), ("B_all_21", w_all)]:
        v = (w["BlockForest"] - w["RSF"]).dropna().values
        g = np.random.default_rng(0)
        bs = np.array([v[g.integers(0, len(v), len(v))].mean() for _ in range(10000)])
        e[tag]["blockforest_minus_rsf_ci"] = [round(float(v.mean()), 4), *np.round(np.percentile(bs, [2.5, 97.5]), 4).tolist()]
    res[an] = e

# ---- result files ---------------------------------------------------------------------------------------------
rows = []
for an, src, cond in [("multiomics", per_ds, "A0"), ("twoblocks", per_ds, "A0"), ("twoblocks_mutation", per_ds, "A0"),
                      ("multiomics", pooled, "A0_pooled"), ("twoblocks", pooled, "A0_pooled"), ("twoblocks_mutation", pooled, "A0_pooled")]:
    t = src[src.analysis == an]
    for _, r in t.iterrows():
        rows.append(["P0417", f"{an}:{r.dataset}", r.method, cond, 0, "cindex", r.cindex, "survival"])
for an, e in res.items():
    for cond in ["A_published_20", "B_all_21"]:
        for m, v in e[cond]["mean_ranks"].items():
            rows.append(["P0417", f"{an}:aggregate", m, cond, 0, "mean_rank", v, "survival"])
        for m, v in e[cond]["mean_cindex"].items():
            rows.append(["P0417", f"{an}:aggregate", m, cond, 0, "mean_cindex_across_datasets", v, "survival"])
        for m, v in e[cond]["holm_p"].items():
            rows.append(["P0417", f"{an}:aggregate", m, cond, 0, "holm_p_vs_RSF", v, "survival"])
T = pd.DataFrame(rows, columns=["study_id", "dataset", "model", "condition", "seed", "metric", "value", "task"])
out = ROOT / "results/reproduction/P0417_metrics.tsv"; out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out, sep="\t", index=False, float_format="%.6g")

for an in ["multiomics", "twoblocks", "twoblocks_mutation"]:
    s = d[d.analysis == an]
    runs = [dict(index=np.arange(len(g)), y=g[["time", "status"]].values, score=g.risk.values, pred=g.risk.values,
                 fold=g.fold.values, condition="A0", seed=0)
            for _, g in [(k, s[(s.dataset == k[0]) & (s.method == k[1])]) for k in
                         sorted({(a, b) for a, b in zip(s.dataset, s.method)})] if len(g)]
    # one file per analysis: dataset and method are carried in the sample label
    lab = np.concatenate([(s[(s.dataset == k[0]) & (s.method == k[1])].dataset + "|" + s[(s.dataset == k[0]) & (s.method == k[1])].method
                           + "|rep" + s[(s.dataset == k[0]) & (s.method == k[1])].cvind.astype(str)).values
                          for k in sorted({(a, b) for a, b in zip(s.dataset, s.method)})])
    flat = [dict(index=np.arange(len(lab)), y=np.vstack([r["y"] for r in runs]),
                 score=np.concatenate([r["score"] for r in runs]), pred=np.concatenate([r["pred"] for r in runs]),
                 fold=np.concatenate([r["fold"] for r in runs]), condition="A0", seed=0)]
    save_predictions("P0417", flat, ids=lab, suffix="_" + an)

(Path(__file__).parent / "results.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
