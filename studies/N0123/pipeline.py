"""N0123 - the chain that produces both the features and the target, and the conditions that move it.

The classifier of the paper takes the 5000 most variably methylated CpGs as its INPUT and predicts, as its
TARGET, which of two clusters a sample falls in, where the clusters come from Ward clustering of the
z-standardised MeDeCom proportions computed FROM THOSE SAME 5000 CpGs.  There are therefore exactly two
fitted paths that can be moved:

  varsel  the 5000-most-variable-CpG selection.  It is the only step on the classifier's feature side, and
          it also sits upstream of the target.  L2, unsupervised.
  label   MeDeCom (kappa=8, lambda=0.001) -> z-standardisation of the 8 proportions -> Ward into 2 clusters.
          This is the whole of the target's definition.  L3 plus L2.

With two paths the plan's C_<step> and K_<step> conditions coincide pairwise, so the grid is four cells:

  A          varsel all, label all   the paper's order of operations
  C_varsel   varsel fold, label all   only the CpG selection corrected  (== K_label)
  C_label    varsel all, label fold   only the target's chain corrected (== K_varsel)
  B          varsel fold, label fold  every fitted step inside the fold

A and C_varsel predict the SAME target and are strictly like-for-like.  B and C_label predict a target that
is recomputed inside each fold, so their accuracy is not measured against the same labels as A's; that is a
property of the analysis, not of this code, and notes.md reports it as the finding rather than hiding it in
a delta.  Folds are drawn once per seed, stratified on the all-sample reference labels, and are identical in
every condition, as are the model, the grid, the search budget and the metric.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

PROC = Path("/data/rba4/processed/N0123")
RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"
WORKER = Path(__file__).resolve().parent / "medecom_jobs.R"

# fixed by the paper: "the cross-validation error pointed to selecting eight components (parameter k) and
# the regularization parameter lambda as 0.001"
KAPPA = 8
LAMBDA = 0.001
N_VARIABLE = 5000          # "The protocol selected the 5000 most variably methylated CpG sites"
NINIT = 10                 # random restarts of the factoriser; identical in every condition
ITERMAX = 1000

# L1 logistic regression; glmnet's lambda path reparametrised as sklearn's C
C_GRID = tuple(np.logspace(-2, 2, 13))

CONDITIONS = {
    "A":        ("all", "all"),
    "C_varsel": ("fold", "all"),
    "C_label":  ("all", "fold"),
    "B":        ("fold", "fold"),
}
# the plan's K_<step> names for the same two-path grid
ALIASES = {"K_label": "C_varsel", "K_varsel": "C_label"}


# ----------------------------------------------------------------------------- data
def load() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    import csv

    B = np.load(PROC / "beta_filt.npy")              # cpgs x samples
    cpgs = np.load(PROC / "cpgs_filt.npy")
    with open(PROC / "pheno.tsv") as fh:
        pheno = list(csv.DictReader(fh, delimiter="\t"))
    assert B.shape[1] == len(pheno)
    return B, cpgs, pheno


def top_variable(B: np.ndarray, fit_rows: np.ndarray, k: int = N_VARIABLE) -> np.ndarray:
    """Indices of the k most variably methylated CpGs, variance taken over `fit_rows` only.

    Variance and standard deviation give the same ranking, so "most variably methylated" is unambiguous
    between those two; a MAD-based protocol would not be, and that is recorded as an assumption.
    """
    v = B[:, fit_rows].var(axis=1, ddof=1)
    return np.sort(np.argpartition(-v, k - 1)[:k])


# ----------------------------------------------------------------------------- MeDeCom
def _job_name(tag: str) -> str:
    return tag


def write_job(root: Path, tag: str, D_fit: np.ndarray, D_held: np.ndarray, seed: int) -> str:
    (root / "in").mkdir(parents=True, exist_ok=True)
    (root / "out").mkdir(parents=True, exist_ok=True)
    f = root / "in" / f"{tag}.bin"
    if not (root / "out" / f"{tag}.A").exists():
        with open(f, "wb") as fh:
            fh.write(np.asfortranarray(D_fit, dtype=np.float64).tobytes(order="F"))
            if D_held.shape[1]:
                fh.write(np.asfortranarray(D_held, dtype=np.float64).tobytes(order="F"))
        (root / "in" / f"{tag}.dim").write_text(
            f"{D_fit.shape[0]} {D_fit.shape[1]} {D_held.shape[1]} {KAPPA} {LAMBDA} {NINIT} {ITERMAX} {seed}\n"
        )
    return tag


def run_jobs(root: Path, tags: list[str], n_jobs: int = 2) -> None:
    todo = [t for t in tags if not (root / "out" / f"{t}.A").exists()]
    if not todo:
        return
    chunks = [todo[i::n_jobs] for i in range(n_jobs)]
    procs = [
        subprocess.Popen([RSCRIPT, str(WORKER), str(root), *c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for c in chunks
        if c
    ]
    for p in procs:
        out, _ = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"MeDeCom worker failed:\n{out.decode()[-3000:]}")


def read_job(root: Path, tag: str, n_fit: int, n_held: int) -> tuple[np.ndarray, np.ndarray]:
    v = np.fromfile(root / "out" / f"{tag}.A", dtype=np.float64)
    assert v.size == KAPPA * (n_fit + n_held), (tag, v.size)
    A_fit = v[: KAPPA * n_fit].reshape(KAPPA, n_fit, order="F")
    A_held = v[KAPPA * n_fit:].reshape(KAPPA, n_held, order="F")
    return A_fit.T, A_held.T          # samples x kappa


# ----------------------------------------------------------------------------- the target's chain
def standardise(A_fit: np.ndarray, A_apply: np.ndarray) -> np.ndarray:
    """z-scores of the LMC proportions; the column mean and SD come from the fitting samples only."""
    mu, sd = A_fit.mean(0), A_fit.std(0, ddof=1)
    return (A_apply - mu) / np.where(sd > 0, sd, 1.0)


def ward_two(Z: np.ndarray) -> np.ndarray:
    """Ward's minimum variance method, cut into two clusters; returns labels in {0, 1}."""
    return fcluster(linkage(Z, method="ward"), 2, criterion="maxclust") - 1


def assign_nearest(Z_fit: np.ndarray, lab_fit: np.ndarray, Z_new: np.ndarray) -> np.ndarray:
    cent = np.vstack([Z_fit[lab_fit == c].mean(0) for c in (0, 1)])
    return np.argmin(((Z_new[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)


def align_to_reference(lab_fold: np.ndarray, lab_ref: np.ndarray) -> bool:
    """Should the fold's cluster ids be flipped?  Decided on the FITTING samples only, so no held-out
    information takes part; without some alignment a pooled out-of-fold label would not mean one thing."""
    return bool((lab_fold == lab_ref).mean() < 0.5)


def reference_labels(B: np.ndarray, root: Path, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The authors' own chain, on all 65 samples: 5000 CpGs -> MeDeCom -> z -> Ward.  Returns the labels,
    the selected CpG indices and the standardised proportions."""
    allrows = np.arange(B.shape[1])
    sel = top_variable(B, allrows)
    tag = write_job(root, "ref_all", B[np.ix_(sel, allrows)], np.empty((len(sel), 0)), seed)
    run_jobs(root, [tag])
    A_all, _ = read_job(root, tag, len(allrows), 0)
    Z = standardise(A_all, A_all)
    return ward_two(Z), sel, Z


# ----------------------------------------------------------------------------- classifier
def tune_and_fit(Xtr: np.ndarray, ytr: np.ndarray, seed: int) -> LogisticRegression:
    """Inner cross-validation for the L1 penalty, then a refit on the whole training set.  Identical budget
    in every condition.  This is the paper's "nested 10-fold cross-validation to estimate model performance
    and the hyperparameter lambda simultaneously"."""
    k = int(min(10, np.bincount(ytr).min()))
    best = (-np.inf, C_GRID[len(C_GRID) // 2])
    if k >= 2:
        inner = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(Xtr, ytr))
        for C in C_GRID:
            hits = 0
            for a, b in inner:
                m = _lasso(C, seed).fit(Xtr[a], ytr[a])
                hits += (m.predict(Xtr[b]) == ytr[b]).sum()
            acc = hits / len(ytr)
            if acc > best[0]:
                best = (acc, C)
    return _lasso(best[1], seed).fit(Xtr, ytr)


def _lasso(C: float, seed: int) -> LogisticRegression:
    """Pure L1 logistic regression, the glmnet model of the paper. `l1_ratio=1` with the liblinear solver is
    scikit-learn 1.9's spelling of the deprecated `penalty="l1"` and gives identical coefficients."""
    return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=5000, random_state=seed)


# ----------------------------------------------------------------------------- conditions
def folds_for(y_ref: np.ndarray, seed: int, k: int = 10) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (np.asarray(a), np.asarray(b))
        for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y_ref)), y_ref)
    ]


def plan_jobs(B: np.ndarray, y_ref: np.ndarray, sel_all: np.ndarray, seeds, root: Path, k: int = 10) -> dict:
    """Every per-fold MeDeCom fit the grid needs, keyed by (seed, fold, varsel scope)."""
    jobs: dict = {}
    for seed in seeds:
        for fi, (tr, te) in enumerate(folds_for(y_ref, seed, k)):
            for scope in ("all", "fold"):
                sel = sel_all if scope == "all" else top_variable(B, tr)
                tag = f"s{seed}_f{fi}_{scope}"
                write_job(root, tag, B[np.ix_(sel, tr)], B[np.ix_(sel, te)], seed)
                jobs[(seed, fi, scope)] = (tag, sel, tr, te)
    return jobs


def labels_in_fold(root: Path, tag: str, tr: np.ndarray, te: np.ndarray, y_ref: np.ndarray):
    """The target recomputed inside one fold: MeDeCom on the training samples, the held-out samples
    projected onto the fitted LMC profiles, z-scores from the training samples, Ward on the training
    samples, held-out samples given the nearer training centroid."""
    A_tr, A_te = read_job(root, tag, len(tr), len(te))
    Z_tr = standardise(A_tr, A_tr)
    Z_te = standardise(A_tr, A_te)
    lab_tr = ward_two(Z_tr)
    if align_to_reference(lab_tr, y_ref[tr]):
        lab_tr = 1 - lab_tr
    lab_te = assign_nearest(Z_tr, lab_tr, Z_te)
    return lab_tr, lab_te
