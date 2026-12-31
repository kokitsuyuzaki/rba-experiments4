"""N0061: the TCGAbiolinks normalisation, filter and batch correction moved inside the train/test split.

Conditions
  A0 / A            the published order: normalisation, 25th-percentile filter and ComBat (design ~subtype)
                    all computed on the 378 samples, the 282/96 split taken only afterwards. The authors'
                    split is itself a random stratified quarter, reproduced here as such, so A0 and A are the
                    same run; both names are written.
  B                 all three inside the fold: the two normalisation statistics, the gene mask and the
                    ComBat parameters come from the 282 training samples, and ComBat's design drops the
                    subtype (a held-out sample's subtype is not available to its own transform).
  C_<step>          A with that one step moved inside the fold.
  K_<step>          B with that one step put back on all 378 samples.
  E_combat_unsup    A with ComBat still fitted on all 378 samples but with design ~1, which separates the
                    supervised design from the all-sample fit.
  D                 the simple baseline: the elastic net on log2 counts per million of the raw counts, with
                    no normalisation, filter or batch correction at all.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.base import BaseEstimator, ClassifierMixin
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci
from pipeline import GCQuantNorm, QuantileFilter, Voom, ComBatYear, spearman_outliers

D = Path("/data/rba4/processed/N0061")
RS = str(ROOT / "studies/N0061/glmnet_fit.R")
SEEDS = range(int(os.environ.get("N0061_SEEDS", 10)))
N_JOBS = int(os.environ.get("N0061_JOBS", 5))
TMP = Path("/data/rba4/tmp/N0061/glmnet")


class Glmnet(BaseEstimator, ClassifierMixin):
    """cv.glmnet(family='binomial', type.measure='class', nfolds=5, alpha) at lambda.min, via Rscript.

    Column 0 of X carries the sample's row number and is dropped before the fit."""

    def __init__(self, alpha=0.5, nfolds=5, random_state=0):
        self.alpha, self.nfolds, self.random_state = alpha, nfolds, random_state

    def fit(self, X, y):
        self.Xtr_ = np.asarray(X, float)[:, 1:]
        self.ytr_ = np.asarray(y, int)
        self.classes_ = np.unique(self.ytr_)
        return self

    def _run(self, Xte):
        TMP.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=TMP))
        try:
            for n, M in (("xtr", self.Xtr_), ("xte", np.asarray(Xte, float)[:, 1:])):
                np.asarray(M, float).flatten(order="F").tofile(d / f"{n}.bin")
                (d / f"{n}.dim").write_text(f"{M.shape[0]}\n{M.shape[1]}\n")
            (d / "ytr").write_text("\n".join(map(str, self.ytr_)) + "\n")
            p = subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", RS, str(d), str(self.alpha),
                                str(int(self.random_state)), str(self.nfolds)], capture_output=True, text=True)
            assert (d / "pred").exists(), p.stderr[-2000:]
            pred = np.array([int(x) for x in (d / "pred").read_text().split()])
            prob = np.array([float(x) for x in (d / "prob").read_text().split()])
            sel = np.array([int(x) for x in (d / "selected").read_text().split()], int)
            lam = float((d / "lambda").read_text())
            return pred, prob, sel, lam
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def predict(self, X):
        self.pred_, self.prob_, self.selected_, self.lambda_ = self._run(X)
        return self.pred_

    def predict_proba(self, X):
        if not hasattr(self, "prob_"):
            self.predict(X)
        return np.column_stack([1 - self.prob_, self.prob_])

    def get_support(self):
        m = np.zeros(self.Xtr_.shape[1], bool)
        if hasattr(self, "selected_") and len(self.selected_):
            m[self.selected_] = True
        return m


def quarter_split(y, seed):
    """LASSOFeature: ceiling(n/4) of each class form the test set, the rest is the training set."""
    g = np.random.default_rng(seed)
    te = np.concatenate([g.choice(np.flatnonzero(y == c), int(np.ceil((y == c).sum() / 4)), replace=False)
                         for c in np.unique(y)])
    tr = np.setdiff1d(np.arange(len(y)), te)
    return [(np.sort(tr), np.sort(te))]


def make_pipe(gc, batch, labels, supervised, alpha=0.5):
    return Pipe([Stage("normalize", GCQuantNorm(gc=gc), leak="L2"),
                 Stage("filter", QuantileFilter(0.25), leak="L2"),
                 Stage("voom", Voom(), leak=""),
                 Stage("combat", ComBatYear(batch=batch, labels=labels, supervised=supervised), leak="L2")],
                Glmnet(alpha))


def main():
    counts = pd.read_pickle(D / "raw_counts.pkl")                 # genes x samples
    s = pd.read_csv(D / "samples.tsv", sep="\t")
    gi = pd.read_csv(D / "geneInfoHT.tsv", sep="\t", index_col=0)
    gi = gi[gi["geneLength"].notna()]
    genes = [g for g in gi.index if g in set(counts.index)]
    counts = counts.loc[genes]
    gc = gi.loc[genes, "gcContent"].to_numpy(float)
    y = (s["label"].to_numpy() == "T-ALL").astype(int)
    batch = s["year"].to_numpy()
    ids = s["case"].to_numpy()
    X = np.hstack([np.arange(len(y), dtype=float)[:, None], counts.T.to_numpy(float)])
    print("samples x genes", X.shape, "T-ALL", int(y.sum()), flush=True)

    m, out = spearman_outliers(counts.to_numpy(float), 0.6)
    print(f"TCGAanalyze_Preprocessing(cor.cut=0.6): {int(out.sum())} outliers "
          f"(mean Spearman {m.min():.3f}-{m.max():.3f})", flush=True)

    sup = make_pipe(gc, batch, y, True)
    uns = make_pipe(gc, batch, y, False)
    STEPS = ("normalize", "filter", "combat")
    conds = {"A0": (sup, set(STEPS)), "A": (sup, set(STEPS)), "B": (uns, set()),
             "E_combat_unsup": (uns, set(STEPS))}
    for st in STEPS:
        conds[f"C_{st}"] = (uns if st == "combat" else sup, set(STEPS) - {st})
        conds[f"K_{st}"] = (sup if st == "combat" else uns, {st})
    base = Pipe([Stage("voom", Voom(), leak="")], Glmnet(0.5))
    conds["D"] = (base, set())

    jobs = [(c, seed) for c in conds for seed in SEEDS]

    def job(c, seed):
        p, leaky = conds[c]
        folds = quarter_split(y, seed)
        r = oof(p, X, y, folds, leaky, seed=seed, nested=False, n_jobs=1)
        r.update(condition=c, seed=seed)
        return r

    runs = Parallel(N_JOBS)(delayed(job)(c, seed) for c, seed in jobs)
    err = {}
    for r in runs:
        err.setdefault(r["condition"], []).append(float((r["pred"] != r["y"]).mean()))
    record("N0061", runs, "binary", dataset="TARGET-ALL-P2 bone marrow primary",
           model="elastic net binomial logistic regression (alpha=0.5)", ids=ids)
    info = dict(
        n_samples=int(len(y)), n_genes_input=int(X.shape[1] - 1),
        outliers_cor_cut_0_6=int(out.sum()),
        prediction_error_percent={c: 100 * float(np.mean(v)) for c, v in err.items()},
        prediction_error_percent_sd={c: 100 * float(np.std(v, ddof=1)) for c, v in err.items()},
        errors_per_run={c: [int(round(e * 96)) for e in v] for c, v in err.items()},
        n_genes_after_filter_median={c: float(np.median([len(x) for r in runs if r["condition"] == c
                                                         for x in r["selected"] if x is not None])) for c in conds},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc", "balanced_accuracy")},
    )
    # the paper's own gene count: normalise and filter once on all 378 samples
    Z = GCQuantNorm(gc=gc).fit(X).transform(X)
    info["genes_after_filter_all_378"] = int(QuantileFilter(0.25).fit(Z).get_support().sum())
    print("genes after normalisation and the 25th-percentile filter on all 378 samples:",
          info["genes_after_filter_all_378"], "(paper: 42271)", flush=True)
    (ROOT / "studies/N0061/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
