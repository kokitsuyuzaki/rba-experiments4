"""N0266 - does the signature transfer to GSE112155, the series the paper calls its validation set?

Section 2.7: "Finally, in the validation dataset GSE112155, the effectiveness of the diagnostic
model is verified."  The paper checks only that the eight genes' group differences agree; no
accuracy is reported there.  This script asks the question the audit cares about: a signature
whose size was chosen on the reporting cross-validation (the paper's order, L6) against one whose
size was chosen by an inner cross-validation on the same 76 samples -- how do the two transfer?

Both arms are trained on all 76 merged samples, so this is not the A/B contrast; it isolates the
subset-size choice.  Cross-cohort scale is handled by standardising each gene within each cohort
(a per-cohort transform; GSE112155's batch is absent from the merged set, so ComBat cannot map it).

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
        /data/conda/envs/rba4-py/bin/python studies/N0266/external.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rba4.steps import ComBat                                       # noqa: E402
from pipeline import DegPool, Screen, kegg_pool_mask, svm_estimator  # noqa: E402

PROC = Path("/data/rba4/processed/N0266")
HERE = Path(__file__).resolve().parent
K_GRID = [15, 19, 30, 50]


def zscore(X):
    s = X.std(0, ddof=1)
    return (X - X.mean(0)) / np.where(s > 0, s, 1)


def fit_eval(Zd, y, k, genes_d, Xv, yv, gv):
    sc = Screen(k=k).fit(Zd, y)
    names = genes_d[sc.mask_]
    cols = [i for i, g in enumerate(gv) if g in set(names.tolist())]
    keep = [j for j, g in enumerate(names) if g in set(gv[cols].tolist())]
    if not cols:
        return None
    tr = zscore(sc.transform(Zd)[:, keep])
    te = zscore(Xv[:, cols])
    # align column order by gene name
    order = np.argsort(np.asarray(names)[keep], kind="stable")
    order_v = np.argsort(gv[cols], kind="stable")
    m = svm_estimator().fit(tr[:, order], y)
    s = m.decision_function(te[:, order_v])
    p = m.predict(te[:, order_v])
    return {"k": int(k), "n_genes": int(len(keep)),
            "genes": sorted(np.asarray(names)[keep].tolist()),
            "accuracy": float(accuracy_score(yv, p)),
            "balanced_accuracy": float(balanced_accuracy_score(yv, p)),
            "mcc": float(matthews_corrcoef(yv, p)),
            "auroc": float(roc_auc_score(yv, s))}


def main():
    d = np.load(PROC / "merged.npz", allow_pickle=True)
    X, y, batch, genes = d["X"], d["y"].astype(int), d["batch"], d["genes"]
    v = np.load(PROC / "validation.npz", allow_pickle=True)
    Xv, yv, gv = v["X"], v["y"].astype(int), v["genes"]
    pool = kegg_pool_mask(genes, PROC / "kegg_pool.txt")

    Z = ComBat(n_cov=0).fit(np.c_[batch, X]).transform(np.c_[batch, X])
    dp = DegPool(pool=pool).fit(Z, y)
    Zd, genes_d = dp.transform(Z), genes[dp.get_support()]

    # size chosen on the reporting CV, on all 76 samples (the paper's order)
    folds = list(StratifiedKFold(10, shuffle=True, random_state=0).split(np.arange(len(y)), y))
    cv_acc = {}
    for k in K_GRID:
        sc = Screen(k=k).fit(Zd, y)
        Zs = sc.transform(Zd)
        yh = np.empty(len(y), int)
        for tr, te in folds:
            mu, sd = Zs[tr].mean(0), np.where(Zs[tr].std(0, ddof=1) > 0, Zs[tr].std(0, ddof=1), 1)
            yh[te] = svm_estimator().fit((Zs[tr] - mu) / sd, y[tr]).predict((Zs[te] - mu) / sd)
        cv_acc[k] = float(accuracy_score(y, yh))
    k_report = max(cv_acc, key=cv_acc.get)

    # size chosen by an inner CV that never sees the reporting folds' scores
    inner = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.arange(len(y)), y))
    inner_acc = {}
    for k in K_GRID:
        yh = np.empty(len(y), int)
        for tr, te in inner:
            dpi = DegPool(pool=pool).fit(Z[tr], y[tr])
            A, B = dpi.transform(Z[tr]), dpi.transform(Z[te])
            sc = Screen(k=k).fit(A, y[tr])
            a, b = sc.transform(A), sc.transform(B)
            mu, sd = a.mean(0), np.where(a.std(0, ddof=1) > 0, a.std(0, ddof=1), 1)
            yh[te] = svm_estimator().fit((a - mu) / sd, y[tr]).predict((b - mu) / sd)
        inner_acc[k] = float(accuracy_score(y, yh))
    k_inner = max(inner_acc, key=inner_acc.get)

    out = {
        "n_validation": int(len(yv)), "n_validation_KC": int(yv.sum()),
        "reporting_cv_accuracy_by_k": cv_acc, "k_chosen_on_reporting_cv": int(k_report),
        "inner_cv_accuracy_by_k": inner_acc, "k_chosen_by_inner_cv": int(k_inner),
        "external_k_reporting": fit_eval(Zd, y, k_report, genes_d, Xv, yv, gv),
        "external_k_inner": fit_eval(Zd, y, k_inner, genes_d, Xv, yv, gv),
        "external_published_eight": None,
    }

    pub = ["AREG", "BBC3", "DUSP2", "MAP3K8", "SMAD7", "CDKN1A", "JUN", "LIF"]
    cols = [i for i, g in enumerate(gv) if g in set(pub)]
    src = [i for i, g in enumerate(genes) if g in set(gv[cols].tolist())]
    if cols:
        o1 = np.argsort(genes[src], kind="stable")
        o2 = np.argsort(gv[cols], kind="stable")
        m = svm_estimator().fit(zscore(Z[:, src])[:, o1], y)
        s = m.decision_function(zscore(Xv[:, cols])[:, o2])
        p = m.predict(zscore(Xv[:, cols])[:, o2])
        out["external_published_eight"] = {
            "genes": sorted(gv[cols].tolist()),
            "accuracy": float(accuracy_score(yv, p)),
            "balanced_accuracy": float(balanced_accuracy_score(yv, p)),
            "mcc": float(matthews_corrcoef(yv, p)),
            "auroc": float(roc_auc_score(yv, s))}

    (HERE / "external.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
