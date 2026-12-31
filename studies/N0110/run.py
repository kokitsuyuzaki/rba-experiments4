"""N0110: the external-validation target (A versus B on the admitted z-scoring leak) and the
merged-cohort internal cross-validation with the full step decomposition.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0110/run.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rba4.core import Pipe, Stage, run_conditions, splits        # noqa: E402
from rba4.metrics import evaluate, paired_ci, record, save_predictions  # noqa: E402
from rba4.steps import bh, limma_p                               # noqa: E402
from pipeline import Dgea, Drop, Panel, ZScore                   # noqa: E402

PROC = Path("/data/rba4/processed/N0110")
SID = "N0110"
SEEDS = range(20)
SEEDS_CV = range(10)       # the merged-cohort decomposition; see notes.md
PANEL = 50
NJOBS = 8
CODE = {"TCGA": 0, "GTEx": 1, "GSE133624": 2, "GSE236932": 3, "GSE188715": 4}


def load():
    X, M = {}, {}
    for k in CODE:
        X[k] = np.load(PROC / f"{k}_X.npy")
        M[k] = pd.read_csv(PROC / f"{k}_meta.tsv", sep="\t")
    return X, M


def stack(X, M, names, sex="male"):
    xs, ms = [], []
    for n in names:
        m = (M[n].sex == sex).to_numpy()
        xs.append(np.column_stack([np.full(m.sum(), CODE[n], float), X[n][m]]))
        ms.append(M[n][m].assign(dataset=n))
    return np.vstack(xs), pd.concat(ms, ignore_index=True)


def main():
    X, M = load()
    genes = np.array((PROC / "genes.txt").read_text().split())
    Xtr, Mtr = stack(X, M, ["TCGA", "GTEx", "GSE133624"])
    Xex, Mex = stack(X, M, ["GSE236932", "GSE188715"])
    ytr = Mtr.tumour.to_numpy()
    yex = Mex.tumour.to_numpy()
    out = {"n_train": int(len(ytr)), "n_external": int(len(yex)), "n_genes": int(len(genes)),
           "train_by_dataset": Mtr.groupby(["dataset", "tumour"]).size().to_dict().__str__(),
           "external_by_dataset": Mex.groupby(["dataset", "tumour"]).size().to_dict().__str__(),
           "published": {"abstract_auroc_male": 0.932, "table2_auroc_male": 0.923,
                         "table2_f1_male": 0.917, "table2_balanced_accuracy_male": 0.896,
                         "combatseq_auroc_male": 0.945}}

    # ---- the fixed sex-exclusion mask (all 77 GTEx samples, as the paper computes it) ----
    g = X["GTEx"]
    gs = (M["GTEx"].sex == "male").to_numpy().astype(int)
    p = limma_p(g, gs)
    q = bh(p)
    lfc = g[gs == 1].mean(0) - g[gs == 0].mean(0)
    excl = (q < 0.05) & (np.abs(lfc) > 1.0)
    out["n_sex_degs_excluded"] = int(excl.sum())

    # ================= row 1: the abstract's external AUROC =================
    dg = Dgea(exclude=excl).fit(Xtr, ytr)
    out["n_deg_train_all_samples"] = int(dg.n_deg_)
    zs = ZScore().fit(dg.transform(Xtr))
    Dtr = zs.transform(dg.transform(Xtr))
    pn = Panel(k=PANEL, random_state=0).fit(Dtr, ytr)
    panel_genes = genes[dg.get_support()][pn.get_support()]
    out["n_selected_all_samples"] = int(PANEL)
    out["panel_genes"] = sorted(panel_genes.tolist())
    rf = RandomForestClassifier(500, random_state=0, n_jobs=1,
                                class_weight="balanced").fit(Drop().transform(
                                    pn.transform(Dtr)), ytr)

    def feats(Z):
        """A raw log2-TPM matrix to the 50 panel columns, in the paper's order of operations."""
        return Drop().transform(pn.transform(Z))

    Dex = dg.transform(Xex)        # the DEG filter is a fixed column mask from the training cohort

    def ext_scores(fit_rows):
        """z-score each external dataset from `fit_rows` of that dataset, then score all rows."""
        z = ZScore()
        z.stats_ = {}
        for b in np.unique(Dex[:, 0]):
            sel = fit_rows & (Dex[:, 0] == b)
            V = Dex[sel, 1:]
            s = V.std(0)
            z.stats_[b] = (V.mean(0), np.where(s > 0, s, 1.0))
        z.fallback_ = (np.zeros(Dex.shape[1] - 1), np.ones(Dex.shape[1] - 1))
        F = feats(z.transform(Dex))
        return rf.predict_proba(F)[:, 1], rf.predict(F)

    strat = (Mex.dataset.astype(str) + "|" + Mex.tumour.astype(str)).to_numpy()
    runs = []
    for seed in SEEDS:
        for cond in ("A", "B"):
            idx, sc, pr, fo = [], [], [], []
            for k, (tr, te) in enumerate(splits(strat, "stratified", 5, seed)):
                rows = np.ones(len(yex), bool) if cond == "A" else np.isin(
                    np.arange(len(yex)), tr)
                s, h = ext_scores(rows)
                idx.append(te); sc.append(s[te]); pr.append(h[te]); fo.append(np.full(len(te), k))
            i = np.concatenate(idx)
            runs.append(dict(index=i, y=yex[i], score=np.concatenate(sc),
                             pred=np.concatenate(pr), fold=np.concatenate(fo),
                             params=[{}] * 5, selected=[None] * 5, condition=cond, seed=seed))
    t1 = record(SID, runs, task="binary", dataset="external_male_tumour_vs_nontumour",
                model="random_forest_top50", ids=Mex["sample"].to_numpy())
    piv = t1[t1.metric == "auroc"].groupby("condition").value.agg(["mean", "std"])
    print("row1\n" + piv.to_string(), flush=True)
    out["external"] = {
        "conditions": {m: t1[t1.metric == m].groupby("condition").value.mean().to_dict()
                       for m in ("auroc", "f1", "balanced_accuracy", "accuracy", "auprc")},
        "delta_auroc": list(map(float, paired_ci(runs, "auroc", a="A", b="B", n=1000, seed=0))),
        "delta_f1": list(map(float, paired_ci(runs, "f1", a="A", b="B", n=1000, seed=0))),
    }
    # the paper's own statistic: the mean of the two datasets' AUROCs, under each arm
    per = {}
    for cond in ("A", "B"):
        rs = [r for r in runs if r["condition"] == cond]
        vals = {}
        for ds in ("GSE236932", "GSE188715"):
            m = (Mex.dataset == ds).to_numpy()
            v = []
            for r in rs:
                sel = m[r["index"]]
                if len(np.unique(r["y"][sel])) > 1:
                    v.append(evaluate(r["y"][sel], np.asarray(r["score"])[sel],
                                      r["pred"][sel])["auroc"])
            vals[ds] = float(np.mean(v))
        vals["mean_of_two"] = float(np.mean(list(vals.values())))
        per[cond] = vals
    out["external"]["per_dataset_auroc"] = per
    out["A0"] = {"auroc_mean_of_two_datasets": per["A"]["mean_of_two"],
                 "note": ("condition A is the paper's own procedure for the external sets - the "
                          "panel and the classifier come from the training cohort, each external "
                          "set is standardised with its own samples' mean and standard "
                          "deviation - so A0 and A coincide; the fold split only decides which "
                          "samples B's standardisation may use")}

    # ================= row 2: the merged cohort's own 5-fold cross-validation =================
    st = [Stage("dgea", Dgea(exclude=excl), leak="L1"),
          Stage("zscore", ZScore(), leak="L2"),
          Stage("panel", Panel(k=PANEL), leak="L1"),
          Stage("drop", Drop())]
    pipe = Pipe(st, RandomForestClassifier(500, n_jobs=1, class_weight="balanced"))
    runs2 = run_conditions(pipe, Xtr, ytr, "stratified", k=5, seeds=SEEDS_CV, n_jobs=NJOBS)
    t2 = record(SID, runs2, task="binary", dataset="merged_male_tumour_vs_nontumour",
                model="random_forest_top50", ids=Mtr["sample"].to_numpy(), suffix="_merged",
                append=True)
    piv2 = t2[t2.metric == "auroc"].groupby("condition").value.agg(["mean", "std"])
    print("row2\n" + piv2.to_string(), flush=True)
    out["merged_cv_note"] = (
        "The paper confines its DESeq2 DGEA and its four selectors to the four training folds of "
        "each split and says so; its one fitted step that is not confined is the per-dataset "
        "z-scoring, which it also admits in print. Condition K_zscore - z-scoring on all samples, "
        "everything else inside the fold - is therefore the paper's own practice, and K_zscore "
        "minus B is the leak the paper actually commits. A, in which all three steps see every "
        "sample, is reported as the upper bound it is and not as what the authors did.")
    out["merged_cv"] = {
        "conditions": {m: t2[t2.metric == m].groupby("condition").value.mean().to_dict()
                       for m in ("auroc", "f1", "balanced_accuracy", "accuracy", "auprc")},
        "n_seeds": len(list(SEEDS_CV))}
    conds = sorted({r["condition"] for r in runs2})
    d = {}
    for c in conds:
        if c != "A":
            d[f"A_minus_{c}"] = list(map(float, paired_ci(runs2, "auroc", a="A", b=c,
                                                          n=1000, seed=0)))
        if c.startswith("K_"):
            d[f"{c}_minus_B"] = list(map(float, paired_ci(runs2, "auroc", a=c, b="B",
                                                          n=1000, seed=0)))
    d["interaction"] = float(d["A_minus_B"][0] - sum(
        d[f"A_minus_C_{s}"][0] for s in ("zscore", "dgea", "panel")))
    out["merged_cv"]["delta"] = d

    # ---- per-fold stability of the panel, no test set involved ----
    jac, ndeg = [], []
    base = set(panel_genes.tolist())
    for seed in SEEDS_CV:
        for tr, _ in splits(ytr, "stratified", 5, seed):
            dd = Dgea(exclude=excl).fit(Xtr[tr], ytr[tr])
            Dd = dd.transform(Xtr)
            D = ZScore().fit(Dd[tr]).transform(Dd)
            pp = Panel(k=PANEL, random_state=seed).fit(D[tr], ytr[tr])
            got = set(genes[dd.get_support()][pp.get_support()].tolist())
            jac.append(len(got & base) / max(1, len(got | base)))
            ndeg.append(int(dd.n_deg_))
    out["per_fold_selection"] = {"panel_jaccard_mean": float(np.mean(jac)),
                                 "panel_jaccard_min": float(np.min(jac)),
                                 "n_deg_median": float(np.median(ndeg))}
    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("external", "merged_cv", "per_fold_selection")},
                     indent=2)[:3000])


if __name__ == "__main__":
    main()
