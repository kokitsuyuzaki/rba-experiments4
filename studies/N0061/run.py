"""N0061: the TCGAbiolinks normalisation, the 25th-percentile filter and the batch correction moved inside the
train/test split.

Conditions
  A0 / A            the published order: normalisation, filter and ComBat (design ~subtype) all computed on
                    the 378 samples, the 282/96 split taken only afterwards. The authors' split is itself a
                    random stratified quarter, reproduced as such, so A0 and A are the same run; both names
                    are written.
  B                 all three inside the fold: the two normalisation statistics, the gene mask and the ComBat
                    parameters come from the 282 training samples, and ComBat's design drops the subtype,
                    because a held-out sample's subtype is not available to its own transform.
  C_<step>          A with that one step moved inside the fold.
  K_<step>          B with that one step put back on all 378 samples.
  E_combat_unsup    A with ComBat still fitted on all 378 samples but with design ~1, which separates the
                    supervised design from the all-sample fit.
  D                 the baseline: the elastic net on voom log counts per million of the raw counts, with no
                    normalisation, no filter and no batch correction.

Only eleven distinct normalisations exist (one on all 378 samples and one per seed's training set), and the
gene mask, voom and ComBat are cheap, so the normalisations are computed once each and cached on disk; every
condition is then assembled from them. The elastic net is R's own cv.glmnet, called through glmnet_fit.R.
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
from joblib import Parallel, delayed
from rba4 import evaluate, record, paired_ci
from pipeline import ComBatYear, GCQuantNorm, QuantileFilter, Voom, spearman_outliers

D = Path("/data/rba4/processed/N0061")
TMP = Path("/data/rba4/tmp/N0061")
NORM = TMP / "norm"
RS = str(ROOT / "studies/N0061/glmnet_fit.R")
SEEDS = list(range(int(os.environ.get("N0061_SEEDS", 10))))
N_JOBS = int(os.environ.get("N0061_JOBS", 5))
ALPHA = 0.5
# condition -> (normalisation on all 378?, filter on all 378?, ComBat on all 378?, subtype in ComBat's design?)
CONDS = {
    "A0": (True, True, True, True),
    "A": (True, True, True, True),
    "B": (False, False, False, False),
    "C_normalize": (False, True, True, True),
    "C_filter": (True, False, True, True),
    "C_combat": (True, True, False, False),
    "K_normalize": (True, False, False, False),
    "K_filter": (False, True, False, False),
    "K_combat": (False, False, True, True),
    "E_combat_unsup": (True, True, True, False),
    "D": (None, None, None, None),
}


def quarter_split(y, seed):
    """LASSOFeature: ceiling(n/4) of each class form the test set, the rest is the training set."""
    g = np.random.default_rng(seed)
    te = np.concatenate([g.choice(np.flatnonzero(y == c), int(np.ceil((y == c).sum() / 4)), replace=False)
                         for c in np.unique(y)])
    tr = np.setdiff1d(np.arange(len(y)), te)
    return np.sort(tr), np.sort(te)


def normalised(X, gc, rows, tag):
    """GCQuantNorm fitted on `rows` and applied to every sample, cached on disk under `tag`."""
    NORM.mkdir(parents=True, exist_ok=True)
    f = NORM / f"{tag}.npy"
    if f.exists():
        return np.load(f)
    n = GCQuantNorm(gc=gc).fit(X[rows])
    Z = n.transform(X)
    np.save(f, Z)
    return Z


def glmnet(Xtr, ytr, Xte, seed, nfolds=5):
    """cv.glmnet(family='binomial', type.measure='class', nfolds=5, alpha=0.5) at lambda.min, via Rscript."""
    TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=TMP))
    try:
        for n, M in (("xtr", Xtr), ("xte", Xte)):
            np.asarray(M, float).flatten(order="F").tofile(d / f"{n}.bin")
            (d / f"{n}.dim").write_text(f"{M.shape[0]}\n{M.shape[1]}\n")
        (d / "ytr").write_text("\n".join(map(str, np.asarray(ytr, int))) + "\n")
        p = subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", RS, str(d), str(ALPHA), str(int(seed)),
                            str(nfolds)], capture_output=True, text=True)
        assert (d / "pred").exists(), p.stderr[-2000:]
        return (np.array([int(x) for x in (d / "pred").read_text().split()]),
                np.array([float(x) for x in (d / "prob").read_text().split()]),
                np.array([int(x) for x in (d / "selected").read_text().split()], int),
                float((d / "lambda").read_text()))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def condition(cond, seed, X, gc, y, batch):
    norm_all, filt_all, combat_all, supervised = CONDS[cond]
    tr, te = quarter_split(y, seed)
    if cond == "D":
        Z = Voom().transform(X)
        Xtr, Xte, mask = Z[tr], Z[te], None
    else:
        Z = normalised(X, gc, np.arange(len(y)) if norm_all else tr, "all" if norm_all else f"tr{seed}")
        f = QuantileFilter(0.25).fit(Z if filt_all else Z[tr])
        mask = f.get_support()
        V = Voom().transform(f.transform(Z))
        cb = ComBatYear(batch=batch, labels=y, supervised=supervised).fit(V if combat_all else V[tr])
        W = cb.transform(V)
        Xtr, Xte = W[tr], W[te]
    pred, prob, sel, lam = glmnet(Xtr[:, 1:], y[tr], Xte[:, 1:], seed)
    chosen = np.flatnonzero(mask)[sel] if mask is not None else sel
    return dict(condition=cond, seed=seed, index=te, y=y[te], pred=pred, score=prob,
                fold=np.zeros(len(te), int), params=[{"lambda": lam, "alpha": ALPHA}] * len(te),
                selected=[chosen] + [None] * (len(te) - 1),
                n_genes=int(Xtr.shape[1] - 1), n_selected=int(len(sel)))


def main():
    counts = pd.read_pickle(D / "raw_counts.pkl")                 # genes x samples
    s = pd.read_csv(D / "samples.tsv", sep="\t")
    gi = pd.read_csv(D / "geneInfoHT.tsv", sep="\t", index_col=0)
    gi = gi[gi["geneLength"].notna()]
    have = set(counts.index)
    genes = [g for g in gi.index if g in have]
    counts = counts.loc[genes]
    gc = gi.loc[genes, "gcContent"].to_numpy(float)
    y = (s["label"].to_numpy() == "T-ALL").astype(int)
    batch = s["year"].to_numpy()
    ids = s["case"].to_numpy()
    X = np.hstack([np.arange(len(y), dtype=float)[:, None], counts.T.to_numpy(float)])
    print("samples x genes", X.shape, "T-ALL", int(y.sum()), "years", sorted(set(batch)), flush=True)

    m, out = spearman_outliers(counts.to_numpy(float), 0.6)
    print(f"TCGAanalyze_Preprocessing(cor.cut=0.6): {int(out.sum())} outliers "
          f"(mean Spearman {m.min():.3f}-{m.max():.3f})", flush=True)

    # the eleven normalisations, built once; the all-378 one also gives the paper's own gene count
    todo = [(np.arange(len(y)), "all")] + [(quarter_split(y, s)[0], f"tr{s}") for s in SEEDS]
    Parallel(min(N_JOBS, len(todo)), verbose=5)(
        delayed(normalised)(X, gc, rows, tag) for rows, tag in todo if not (NORM / f"{tag}.npy").exists())
    Z = normalised(X, gc, np.arange(len(y)), "all")
    n_all = int(QuantileFilter(0.25).fit(Z).get_support().sum())
    print("genes after normalisation and the 25th-percentile filter on all 378 samples:", n_all,
          "(paper: 42271)", flush=True)
    del Z

    jobs = [(c, seed) for c in CONDS for seed in SEEDS]
    runs = Parallel(N_JOBS, verbose=5)(delayed(condition)(c, seed, X, gc, y, batch) for c, seed in jobs)
    record("N0061", runs, "binary", dataset="TARGET-ALL-P2 bone marrow primary",
           model="elastic net binomial logistic regression (alpha=0.5)", ids=ids)

    err = {}
    for r in runs:
        err.setdefault(r["condition"], []).append(float((r["pred"] != r["y"]).mean()))
    info = dict(
        n_samples=int(len(y)), n_genes_input=int(X.shape[1] - 1), n_test=int(len(runs[0]["y"])),
        outliers_cor_cut_0_6=int(out.sum()), genes_after_filter_all_378=n_all,
        prediction_error_percent={c: 100 * float(np.mean(v)) for c, v in err.items()},
        prediction_error_percent_sd={c: 100 * float(np.std(v, ddof=1)) for c, v in err.items()},
        misclassified_per_run={c: [int(round(e * len(runs[0]["y"]))) for e in v] for c, v in err.items()},
        n_genes={c: int(np.median([r["n_genes"] for r in runs if r["condition"] == c])) for c in CONDS},
        n_selected={c: float(np.median([r["n_selected"] for r in runs if r["condition"] == c])) for c in CONDS},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc", "balanced_accuracy")},
    )
    (ROOT / "studies/N0061/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
