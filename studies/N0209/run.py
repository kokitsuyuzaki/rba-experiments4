"""N0209: move the ComBat batch correction of the merged 943-sample cohort inside the 70/30 split.

    Results > Predicting SLE from healthy control blood > Data preparation:
    "We split the merged, batch-corrected dataset into train (70%) and test (30%) sets and standardized the
     train and test sets."

ComBat is the single fitted step that spans the split.  Everything else in the paper's pipeline is already
honest and is therefore treated the same way in every condition:

  * the standardisation uses the training mean and standard deviation (the formula is given in STAR Methods);
  * the SGFI feature-group search and the 10-fold cross-validation that picks the gene-set combination both
    run on the training set only, so the published winner -- IFN + TNF induced genes + Mito Large Ribo, from
    Table S1 -- is used as a fixed feature set in every condition rather than re-searched;
  * the radial SVM's C and gamma are tuned by an inner cross-validation of the training rows in every
    condition, over the ranges the paper gives.

ComBat is fitted on all 12,726 merged genes, as in the paper, and the published gene set is taken afterwards:
the empirical-Bayes shrinkage pools across genes, so subsetting first would not be the same estimator.

With a single leaking step, C_combat is condition B and K_combat is condition A; both labels are written out
so that the per-step table is complete.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci
from rba4.steps import ComBat
from sklearn import metrics as M
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVC

D = Path("/data/rba4/processed/N0209")
SEEDS = range(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20)
NJOBS = 4
GENE_SETS = ["IFN", "TNF induced genes", "Mito Large Ribo"]      # the published final model
GRID = {"est__C": [2.0 ** -5, 1.0, 2.0 ** 5, 2.0 ** 10, 2.0 ** 15], "est__gamma": [1e-4, 1e-3, 1e-2]}


class ComBatKeep(ComBat):
    """Parametric ComBat that leaves the batch code in column 0 of the output."""
    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :1], super().transform(X)])


class Pick(BaseEstimator, TransformerMixin):
    """Drop the batch code and keep the published gene set; a fixed column list, nothing is fitted."""
    def __init__(self, cols=()): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X): return np.asarray(X, float)[:, 1:][:, list(self.cols)]


class Standardise(BaseEstimator, TransformerMixin):
    """z-score with the fitting rows' mean and standard deviation (the paper's own formula)."""
    def fit(self, X, y=None):
        Z = np.asarray(X, float)
        self.mu_ = Z.mean(0); s = Z.std(0, ddof=1); self.sd_ = np.where(s > 0, s, 1.0); return self
    def transform(self, X): return (np.asarray(X, float) - self.mu_) / self.sd_


def auroc(y, s): return M.roc_auc_score(y, s)


def main():
    Z = pd.read_pickle(D / "merged.pkl")
    S = pd.read_csv(D / "samples.tsv", sep="\t", index_col=0).loc[Z.index]
    gs = pd.read_csv(Path(__file__).parent / "table_s1_gene_sets.tsv", sep="\t")
    want = sorted(set(gs.loc[gs.gene_set.isin(GENE_SETS), "gene_symbol"]))
    cols = [i for i, g in enumerate(Z.columns) if g in set(want)]
    genes = [Z.columns[i] for i in cols]
    print(f"cohort {Z.shape[0]} samples x {Z.shape[1]} genes (the paper: 943 x 13,111)", flush=True)
    print(f"feature set {len(genes)} of {len(want)} gene-set members present (the paper's final model: 189)",
          flush=True)
    print(S.groupby(["batch", "label"]).size().unstack(fill_value=0).to_string(), flush=True)

    batches = sorted(S.batch.unique()); code = {b: float(i) for i, b in enumerate(batches)}
    X = np.hstack([S.batch.map(code).values[:, None], Z.values.astype(float)])
    y = S.label.values.astype(int)

    p = Pipe([Stage("combat", ComBatKeep(n_cov=0), leak="L2"),
              Stage("pick", Pick(cols=cols), leak=""),
              Stage("scale", Standardise(), leak="")],
             SVC(kernel="rbf"), grid=GRID, scorer=auroc, inner=3)

    CONDS = {"A": {"combat"}, "B": set()}
    ALIAS = {"K_combat": "A", "C_combat": "B"}        # one leaking step: identical by construction

    def job(name, leaky, s):
        t0 = time.time()
        r = oof(p, X, y, splits(y, "holdout", seed=s, test_size=0.3), leaky, seed=s, nested=True, n_jobs=1)
        r.update(condition=name, seed=s)
        print(f"{name} seed {s:2d}  AUROC {evaluate(r['y'], r['score'], r['pred'])['auroc']:.4f}  "
              f"{r['params'][0]}  {time.time() - t0:.0f}s", flush=True)
        return r

    runs = list(Parallel(NJOBS)(delayed(job)(n, l, s) for n, l in CONDS.items() for s in SEEDS))
    for alias, src in ALIAS.items():
        runs += [{**r, "condition": alias} for r in runs if r["condition"] == src]

    record("N0209", runs, "binary", dataset="nine batches merged (SLE vs control whole blood)",
           model="radial-kernel SVM on IFN + TNF induced genes + Mito Large Ribo",
           ids=np.array(S.index))

    tab = {}
    for c in list(CONDS) + list(ALIAS):
        v = [evaluate(r["y"], r["score"], r["pred"]) for r in runs if r["condition"] == c]
        tab[c] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
    perseed = {c: [float(evaluate(r["y"], r["score"], r["pred"])["auroc"])
                   for r in runs if r["condition"] == c] for c in CONDS}
    chk = pd.read_csv(D / "cohort_check.tsv", sep="\t")
    out = dict(
        n_samples=int(len(y)), n_sle=int(y.sum()), n_ctl=int((y == 0).sum()),
        n_samples_published=943, n_genes_merged=int(Z.shape[1]), n_genes_published=13111,
        n_features=len(genes), n_gene_set_members=len(want), n_features_published=189,
        cohort_check=chk.to_dict("records"),
        published_value=0.979,
        published_claim=("Our best model achieved an AUC of 0.979 (Figure 2B) using the combination of IFN, "
                         "TNF induced genes, and Mito Large Ribo gene sets"),
        seeds=len(list(SEEDS)), grid={k: list(map(float, v)) for k, v in GRID.items()},
        conditions=tab, auroc_per_seed=perseed,
        A0_note=("the authors' own 70/30 split is not identifiable, so condition A -- the paper's order of "
                 "operations over repeated stratified 70/30 splits -- stands in for A0"),
        A0_auroc=tab["A"]["auroc"], A0_auroc_range=[min(perseed["A"]), max(perseed["A"])],
        delta_A_minus_B_pp={m: 100 * (tab["A"][m] - tab["B"][m]) for m in ("auroc", "accuracy", "f1")},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("auroc",)})
    (ROOT / "studies/N0209/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "cohort_check"}, indent=1))


if __name__ == "__main__":
    main()
