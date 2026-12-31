"""N0063: conditions A, B, C_<step>, K_<step>, the A0 reproduction and the selection diagnostics.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0063/run.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rba4.core import Pipe, Stage, oof, run_conditions, splits          # noqa: E402
from rba4.metrics import evaluate, paired_ci, record                   # noqa: E402
from pipeline import ComBatBatch, DegImrg, LassoRisk, Quantile, SvmRfe  # noqa: E402

PROC = Path("/data/rba4/processed/N0063")
SID = "N0063"
SEEDS = range(20)
K_GRID = [1, 2, 4, 8, 15]          # the paper scans 1..15; see notes.md for the reduction
INNER = 3
NJOBS = 8
PUBLISHED_IMRDEG = ["ABAT", "ACO1", "C19orf12", "PANK2", "PIEZO1", "GDF15", "MTOR", "ALDH1L1",
                    "XK", "ISCU", "MIOX", "KCNJ11", "SST", "IREB2", "KLHL3"]
PUBLISHED_MODEL = ["C19orf12", "IREB2", "XK", "GDF15"]


def acc_scorer(y, s):
    return accuracy_score(np.asarray(y), (np.asarray(s, float) > 0).astype(int))


def load():
    X = np.load(PROC / "X.npy")
    meta = pd.read_csv(PROC / "meta.tsv", sep="\t")
    genes = np.array((PROC / "genes.txt").read_text().split())
    imrg = set((PROC / "imrg.txt").read_text().split())
    keep = np.array([g in imrg for g in genes])
    codes = {s: i for i, s in enumerate(sorted(set(meta.series)))}
    Xb = np.column_stack([np.array([codes[s] for s in meta.series], float), X])
    ranks = rankdata(X, method="average", axis=1) - 1.0
    return Xb, meta.y.to_numpy(), meta, genes, keep, ranks


def build(keep, ranks):
    stages = [Stage("quantile", Quantile(ranks=ranks, keep=keep), leak="L2"),
              Stage("combat", ComBatBatch(), leak="L2"),
              Stage("deg", DegImrg(k=15), leak="L1"),
              Stage("svmrfe", SvmRfe(k=4), leak="L1")]
    return Pipe(stages, LassoRisk(), grid={"svmrfe__k": K_GRID}, scorer=acc_scorer,
                inner=INNER)


def main():
    Xb, y, meta, genes, keep, ranks = load()
    imrg_genes = genes[keep]
    out = {"n_samples": int(len(y)), "n_genes": int(Xb.shape[1] - 1),
           "n_PA": int(y.sum()), "n_control": int((1 - y).sum()),
           "n_imrg_in_matrix": int(keep.sum()),
           "published": {"auc": 0.69, "svm_cv_accuracy_at_4_genes": 0.6835,
                         "svm_cv_error_at_4_genes": 0.365, "n_deg_up": 775,
                         "n_deg_down": 771, "n_imrdeg": 15,
                         "imrdeg": PUBLISHED_IMRDEG, "model_genes": PUBLISHED_MODEL}}

    # ---- the cascade under the authors' order of operations, on all 283 samples ----
    q = Quantile(ranks=ranks).fit(Xb)
    Zfull = q.transform(Xb)
    cfull = ComBatBatch().fit(Zfull).transform(Zfull)
    dthr = DegImrg(keep=keep, alpha=0.05, k=None).fit(cfull, y)
    out["cascade_on_all_samples"] = {
        "n_deg_threshold_rule": int(dthr.n_deg_), "n_deg_up": int(dthr.n_up_),
        "n_deg_down": int(dthr.n_down_),
        "n_imrdeg_threshold_rule": int(dthr.n_deg_in_list_),
        "imrdeg_threshold_rule": sorted(genes[dthr.get_support()].tolist()),
    }

    qk = Quantile(ranks=ranks, keep=keep).fit(Xb)
    Zk = ComBatBatch().fit(qk.transform(Xb)).transform(qk.transform(Xb))
    drank = DegImrg(k=15).fit(Zk, y)
    sel15 = imrg_genes[drank.get_support()]
    out["cascade_on_all_samples"].update(
        imrdeg_rank_rule=sorted(sel15.tolist()),
        n_overlap_with_published_15=len(set(sel15) & set(PUBLISHED_IMRDEG)))
    out["n_selected_all_samples"] = int(drank.get_support().sum())

    V = Zk[:, drank.get_support()]
    curve = {}
    for k in range(1, 16):
        s = SvmRfe(k=k).fit(V, y)
        W = s.transform(V)
        m = LassoRisk().fit(W, y)
        sc = m.decision_function(W)
        curve[k] = {"resub_auc": float(roc_auc_score(y, sc)),
                    "resub_accuracy": float(accuracy_score(y, m.predict(W))),
                    "genes": sorted(sel15[s.get_support()].tolist())}
    out["A0_resubstitution_curve"] = curve
    out["A0"] = {"auc_at_4_genes": curve[4]["resub_auc"],
                 "accuracy_at_4_genes": curve[4]["resub_accuracy"],
                 "genes_at_4": curve[4]["genes"],
                 "note": ("the published AUC 0.69 is the ROC of the LASSO risk score computed "
                          "on the same 283 samples that every fitted step saw, i.e. a "
                          "resubstitution figure (Fig 8D); this is A0")}
    out["n_selected_all_samples_after_rfe"] = 4

    # ---- the label-bearing variant of the correction, as a bound ----
    cl = ComBatBatch(with_label=True).fit(qk.transform(Xb), y)
    Zl = cl.transform(qk.transform(Xb))
    out["combat_with_label_in_design"] = {
        "max_abs_diff_vs_batch_only": float(np.abs(Zl - Zk).max()),
        "note": ("the paper names only `combat` from sva and gives no design matrix, so the "
                 "label-bearing form is not attributed to it; it is bounded here, see "
                 "conditions_auroc_combat_with_label")}

    # ---- per-fold stability of the two selections ----
    jac, nsel = [], []
    for s in SEEDS:
        for tr, _ in splits(y, "stratified", 10, s):
            qq = Quantile(ranks=ranks, keep=keep).fit(Xb[tr])
            Z = qq.transform(Xb)
            cc = ComBatBatch().fit(Z[tr]).transform(Z)
            dd = DegImrg(k=15).fit(cc[tr], y[tr])
            a = set(np.flatnonzero(dd.get_support()).tolist())
            b = set(np.flatnonzero(drank.get_support()).tolist())
            jac.append(len(a & b) / max(1, len(a | b)))
            nsel.append(len(a))
    out["per_fold_selection"] = {"imrdeg_jaccard_mean": float(np.mean(jac)),
                                 "imrdeg_jaccard_min": float(np.min(jac)),
                                 "n_median": float(np.median(nsel))}

    # ---- A / B / C / K ----
    pipe = build(keep, ranks)
    runs = run_conditions(pipe, Xb, y, "stratified", k=10, seeds=SEEDS, n_jobs=NJOBS)
    tbl = record(SID, runs, task="binary", dataset="merged_3_series", model="lasso_risk_score",
                 ids=meta["sample"].to_numpy())
    piv = tbl[tbl.metric == "auroc"].groupby("condition").value.agg(["mean", "std"])
    print(piv.to_string(), flush=True)
    out["conditions_auroc"] = {c: {"mean": float(r["mean"]), "sd": float(r["std"])}
                               for c, r in piv.iterrows()}
    out["conditions_all_metrics"] = {
        m: tbl[tbl.metric == m].groupby("condition").value.mean().to_dict()
        for m in ["auroc", "accuracy", "balanced_accuracy", "f1", "auprc"]}
    chosen = {}
    for r in runs:
        chosen.setdefault(r["condition"], []).extend(p["svmrfe__k"] for p in r["params"])
    out["gene_count_chosen"] = {c: {str(k): v.count(k) for k in sorted(set(v))}
                                for c, v in chosen.items()}

    conds = sorted({r["condition"] for r in runs})
    out["delta"] = {}
    for c in conds:
        if c != "A":
            pt, lo, hi = paired_ci(runs, "auroc", a="A", b=c, n=1000, seed=0)
            out["delta"][f"A_minus_{c}"] = [float(pt), float(lo), float(hi)]
        if c.startswith("K_"):
            pt, lo, hi = paired_ci(runs, "auroc", a=c, b="B", n=1000, seed=0)
            out["delta"][f"{c}_minus_B"] = [float(pt), float(lo), float(hi)]
    singles = [out["delta"][f"A_minus_C_{s}"][0]
               for s in ("quantile", "combat", "deg", "svmrfe", "tuning")]
    out["interaction_auroc"] = float(out["delta"]["A_minus_B"][0] - sum(singles))

    # ---- the same A and B with the outcome in the ComBat design, as a bound ----
    st = [Stage("quantile", Quantile(ranks=ranks, keep=keep), leak="L2"),
          Stage("combat", ComBatBatch(with_label=True), leak="L2"),
          Stage("deg", DegImrg(k=15), leak="L1"),
          Stage("svmrfe", SvmRfe(k=4), leak="L1")]
    pl = Pipe(st, LassoRisk(), grid={"svmrfe__k": K_GRID}, scorer=acc_scorer, inner=INNER)

    def one(cond, seed):
        leaky = {"quantile", "combat", "deg", "svmrfe", "tuning"} if cond == "A" else set()
        r = oof(pl, Xb, y, splits(y, "stratified", 10, seed), leaky, seed)
        return {**r, "condition": cond, "seed": seed}

    lab = Parallel(NJOBS)(delayed(one)(c, s) for s in SEEDS for c in ("A", "B"))
    lt = record(SID, lab, task="binary", dataset="merged_3_series_label_in_combat_design",
                model="lasso_risk_score", ids=meta["sample"].to_numpy(),
                suffix="_labeldesign", append=True)
    lp = lt[lt.metric == "auroc"].groupby("condition").value.mean()
    out["conditions_auroc_combat_with_label"] = {c: float(v) for c, v in lp.items()}
    pt, lo, hi = paired_ci(lab, "auroc", a="A", b="B", n=1000, seed=0)
    out["delta"]["label_design_A_minus_B"] = [float(pt), float(lo), float(hi)]

    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("cascade_on_all_samples", "A0",
                                          "per_fold_selection", "conditions_auroc",
                                          "delta")}, indent=2))


if __name__ == "__main__":
    main()
