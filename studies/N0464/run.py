"""N0464: the ComBat harmonisation, the limma differential expression and the LASSO/random-forest hub-gene
cascade moved inside the folds of the paper's own 5-fold cross-validation.

Conditions
  A0              the paper's own seven hub genes (IBSP, XAF1, SCAMP5, SAMD9L, MYBL1, PCDH12, CDH19), named in
                  Methods 2.6, on the ComBat-corrected matrix of all 168 samples with the AS/Control label in
                  the design, scored by 5-fold cross-validation. This is the run that is compared with the
                  published mean 5-fold AUC of 0.984.
  A               the paper's order of operations with the cascade reconstructed: ComBat (design ~ AS/Control),
                  limma, cv.glmnet lambda.1se and the random-forest Gini ranking all on all 168 samples.
  B               every one of those three steps fitted inside the outer training fold, with ComBat's design
                  reduced to ~1, because a held-out sample's AS/Control status is not available to its own
                  transform.
  C_<step>        A with that one step moved inside the fold.
  K_<step>        B with that one step put back on all 168 samples.
  E_all_unsup     A with ComBat still fitted on all 168 samples but with design ~1.
  E_K_unsup       K_combat with design ~1: ComBat alone on all 168 samples, without the labels, everything
                  else inside the fold.
  D               the baseline: no harmonisation at all, the seven most significant genes by a Welch t-test
                  inside the fold, the same logistic regression.

E_all_unsup and E_K_unsup exist to separate the two things the paper's ComBat call confounds: the SCOPE of the
fit (all 168 samples rather than the training rows) and the CONTENT of the design matrix (the outcome label).
A - E_all_unsup is the design; E_all_unsup - C_combat is the scope. The same decomposition is available with
everything else held inside the fold, as K_combat / E_K_unsup / B.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from joblib import Parallel, delayed                                     # noqa: E402
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from rba4 import Pipe, Stage, oof, paired_ci, record, splits            # noqa: E402
from rba4.steps import Keep, Select, welch_p                            # noqa: E402
from pipeline import ComBatMerge, DropIndex, HubGenes, LimmaDEG, limma_table   # noqa: E402

D = Path("/data/rba4/processed/N0464")
SEEDS = list(range(int(os.environ.get("N0464_SEEDS", 20))))
N_JOBS = int(os.environ.get("N0464_JOBS", 8))
K = 5                                   # Methods 2.7: 5-fold cross-validation within the training cohort
N_HUB = 7                               # Methods 2.6: seven hub genes enter the diagnostic model
PAPER_HUB = ["IBSP", "XAF1", "SCAMP5", "SAMD9L", "MYBL1", "PCDH12", "CDH19"]

#: condition -> (stages fitted on all 168 samples, AS/Control in ComBat's design)
CONDS = {
    "A":           ({"combat", "deg", "hub"}, True),
    "B":           (set(), False),
    "C_combat":    ({"deg", "hub"}, False),
    "C_deg":       ({"combat", "hub"}, True),
    "C_hub":       ({"combat", "deg"}, True),
    "K_combat":    ({"combat"}, True),
    "K_deg":       ({"deg"}, False),
    "K_hub":       ({"hub"}, False),
    "E_all_unsup": ({"combat", "deg", "hub"}, False),
    "E_K_unsup":   ({"combat"}, False),
}


def glm():
    """Methods 2.7: a multivariable logistic regression fitted by maximum likelihood, i.e. R's glm.

    C=inf is scikit-learn 1.9's spelling of an unpenalised fit; it gives coefficients identical to the
    deprecated penalty=None.
    """
    return LogisticRegression(C=np.inf, max_iter=5000)


def cascade_pipe(batch, labels, supervised, seed):
    return Pipe(stages=[
        Stage("combat", ComBatMerge(batch=batch, labels=labels, supervised=supervised), leak="L2"),
        Stage("deg", LimmaDEG(classes=[1, 0]), leak="L1"),
        Stage("hub", HubGenes(n_hub=N_HUB, random_state=seed), leak="L1"),
    ], est=glm())


def one(cond, seed, M, y, batch, genes):
    folds = splits(y, "stratified", K, seed)
    for tr, _ in folds:
        assert len(np.unique(np.asarray(batch)[tr])) == 2, "a training fold holds only one series"
    if cond == "D":
        pipe = Pipe(stages=[Stage("drop", DropIndex()), Stage("sel", Select(welch_p, k=N_HUB))], est=glm())
        leaky = set()
    elif cond == "A0":
        mask = np.isin(genes, PAPER_HUB)
        pipe = Pipe(stages=[
            Stage("combat", ComBatMerge(batch=batch, labels=y, supervised=True), leak="L2"),
            Stage("drop", DropIndex()),
            Stage("paper_hub", Keep(rule=lambda X, y_=None: mask)),
        ], est=glm())
        leaky = {"combat"}
    else:
        leaky, sup = CONDS[cond]
        pipe = cascade_pipe(batch, y, sup, seed)
    r = oof(pipe, M, y, folds, leaky=leaky, seed=seed, nested=False)
    r.update(condition=cond, seed=seed)
    return r


def selection_counts(M, y, batch, genes, seeds):
    """What the two selection steps keep, under the paper's order and inside the folds."""
    out = {}
    cb = ComBatMerge(batch=batch, labels=y, supervised=True).fit(M)
    Z = cb.transform(M)
    deg = LimmaDEG(classes=[1, 0]).fit(Z, y)
    out["n_deg_all_samples"] = int(deg.mask_.sum())
    out["n_deg_up_all_samples"] = deg.n_up_
    out["n_deg_down_all_samples"] = deg.n_down_
    p, q, lfc = limma_table(Z[:, 1:], y, [1, 0])
    out["top15_deg_by_adjusted_p"] = [[str(genes[i]), round(float(lfc[i]), 3), float(f"{q[i]:.3g}")]
                                      for i in np.argsort(q, kind="stable")[:15]]
    sub = Z[:, np.r_[0, 1 + np.flatnonzero(deg.mask_)]]
    dg = genes[deg.mask_]
    cand, hub = [], []
    for s in seeds[:5]:
        h = HubGenes(n_hub=N_HUB, random_state=s).fit(sub, y)
        cand.append(h.n_candidates_)
        hub.append(sorted(str(x) for x in dg[h.hub_]))
    out["n_lasso_candidates_all_samples"] = cand
    out["hub_genes_all_samples"] = hub
    out["n_selected_all_samples"] = N_HUB
    out["paper_hub_genes_recovered"] = sorted(set(hub[0]) & set(PAPER_HUB))
    # in-fold counts, for the same five seeds
    nd, nc = [], []
    for s in seeds[:5]:
        for tr, _ in splits(y, "stratified", K, s):
            c = ComBatMerge(batch=batch, labels=y, supervised=False).fit(M[tr])
            Zf = c.transform(M)
            d = LimmaDEG(classes=[1, 0]).fit(Zf[tr], y[tr])
            nd.append(int(d.mask_.sum()))
            h = HubGenes(n_hub=N_HUB, random_state=s).fit(Zf[tr][:, np.r_[0, 1 + np.flatnonzero(d.mask_)]], y[tr])
            nc.append(h.n_candidates_)
    out["n_deg_in_fold"] = dict(median=float(np.median(nd)), min=int(min(nd)), max=int(max(nd)))
    out["n_lasso_candidates_in_fold"] = dict(median=float(np.median(nc)), min=int(min(nc)), max=int(max(nc)))
    out["n_selected_in_fold"] = N_HUB
    return out, Z, deg


def main():
    X = pd.read_pickle(D / "expr.pkl")
    s = pd.read_csv(D / "samples.tsv", sep="\t")
    genes = np.asarray(X.columns)
    y = (s["label"].to_numpy() == "AS").astype(int)
    batch = s["series"].to_numpy()
    ids = s["sample"].to_numpy()
    M = np.hstack([np.arange(len(y), dtype=float)[:, None], X.to_numpy(float)])
    print("samples x genes", X.shape, "AS", int(y.sum()), "control", int((1 - y).sum()),
          "series", pd.Series(batch).value_counts().to_dict(), flush=True)
    assert set(PAPER_HUB) <= set(genes), set(PAPER_HUB) - set(genes)

    info, Z, deg = selection_counts(M, y, batch, genes, SEEDS)
    print(json.dumps({k: v for k, v in info.items() if k != "top15_deg_by_adjusted_p"}, indent=1), flush=True)

    # the paper's own in-sample figure (Results 3.5: AUC 0.992), on its own seven genes
    from sklearn.metrics import roc_auc_score
    H = Z[:, 1:][:, np.isin(genes, PAPER_HUB)]
    e = glm().fit(H, y)
    info["a0_in_sample_auc_paper_hub_genes"] = float(roc_auc_score(y, e.predict_proba(H)[:, 1]))
    print("in-sample AUC on the paper's seven hub genes:",
          round(info["a0_in_sample_auc_paper_hub_genes"], 4), "(paper: 0.992)", flush=True)

    jobs = [(c, seed) for c in (["A0", "D"] + list(CONDS)) for seed in SEEDS]
    runs = Parallel(N_JOBS, verbose=5)(delayed(one)(c, seed, M, y, batch, genes) for c, seed in jobs)
    t = record("N0464", runs, "binary", dataset="GSE43292 + GSE100927 merged training cohort (n=168)",
               model="logistic regression on seven hub genes", ids=ids)

    # the paper reports the MEAN OF THE FIVE FOLD AUCs, not the AUC of the pooled out-of-fold predictions,
    # so both are kept: the pooled value is this audit's primary (plan section 6) and the fold mean is the
    # one the published 0.984 is comparable with.
    from sklearn.metrics import roc_auc_score as _auc
    fm = {}
    for r in runs:
        v = [_auc(r["y"][r["fold"] == f], np.asarray(r["score"])[r["fold"] == f])
             for f in np.unique(r["fold"]) if len(np.unique(r["y"][r["fold"] == f])) == 2]
        fm.setdefault(r["condition"], []).append(float(np.mean(v)))
    info["auroc_fold_mean"] = {c: float(np.mean(v)) for c, v in fm.items()}
    info["auroc_fold_mean_sd"] = {c: float(np.std(v, ddof=1)) for c, v in fm.items()}
    info["auroc_fold_mean_seed0"] = {c: float(v[0]) for c, v in fm.items()}
    print("fold-mean AUROC:", {c: round(v, 4) for c, v in info["auroc_fold_mean"].items()}, flush=True)

    auc = t[t.metric == "auroc"].groupby("condition").value.agg(["mean", "std"]).round(4)
    print(auc.to_string(), flush=True)
    info["auroc_mean"] = {c: float(v) for c, v in auc["mean"].items()}
    info["auroc_sd"] = {c: float(v) for c, v in auc["std"].items()}
    info["n_seeds"] = len(SEEDS)
    info["ci"] = {}
    for a, b in (("A", "B"), ("A", "E_all_unsup"), ("E_all_unsup", "C_combat"), ("A", "C_combat"),
                 ("K_combat", "B"), ("K_combat", "E_K_unsup"), ("E_K_unsup", "B"), ("A", "D"), ("B", "D"),
                 ("A", "C_deg"), ("A", "C_hub"), ("K_deg", "B"), ("K_hub", "B"), ("A0", "B")):
        for m in ("auroc", "accuracy"):
            info["ci"][f"{a}-{b}:{m}"] = [float(v) for v in paired_ci(runs, m, a=a, b=b)]
    d = info["ci"]
    info["interaction_auroc"] = float(d["A-B:auroc"][0] - sum(d[f"A-C_{s}:auroc"][0] for s in ("combat", "deg", "hub")))
    (ROOT / "studies/N0464/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k in ("ci", "interaction_auroc")}, indent=1))


if __name__ == "__main__":
    main()
