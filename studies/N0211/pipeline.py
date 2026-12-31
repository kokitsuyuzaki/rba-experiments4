"""N0211 — the fitted steps of the GSTRIDE phenotype analysis, each able to be fitted on any set of rows.

Layout of the design matrix handed to `rba4.Pipe`: column 0 is the subject's row index into the arrays
written by prepare.py (waveforms, age, height); columns 1.. are Table 1's 25 features.  Every stage keeps
column 0 untouched except `Phenotype`, which replaces it with the subject's phenotype label, and the
estimator reads column 0 as the group to route each subject to.  Carrying the index this way is what lets
the phenotype step be fitted on the training rows only while still being applied to every row.

The four fitted steps, with the sentences that place them:

  impute  (L2)  "All gait feature inputs were mean-imputed for any missing values and standardized
                 (z-score normalization) before modeling."  (2.5.1. Random Forest)
  scale   (L2)  same sentence.
  phenotype (L3) the four gait phenotypes are k-medoids++ clusters of a DTW dissimilarity matrix over all
                 subjects (2.3.3, 3.1); the models of Table 4 are fitted separately within each phenotype,
                 which is what Table A1's four parameter columns show.
  tuning  (L6)  "the final model was refit on the entire dataset using the best hyperparameter combination
                 (i.e., the one maximizing cross-validated F1)"  (2.5.1. Random Forest)

The DTW dissimilarity itself is **not** a fitted step: each entry is a function of two subjects' own mean
waveforms and their own age and height, so it carries nothing from one subject to another.  What is fitted
is the channel PCA whose basis the waveforms are projected onto, the range used to put the waveform and
basic-data distances on one scale, and the choice of medoids; all three live inside `Phenotype` and move
with it.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
from joblib import Memory
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

PROC = Path("/data/rba4/processed/N0211")
MEMORY = Memory(location="/data/rba4/tmp/N0211_cache", verbose=0)


@functools.lru_cache(maxsize=1)
def arrays():
    """The waveforms and basic data, loaded once per process.  Held module-level rather than passed as a
    constructor parameter so that sklearn's clone() does not deep-copy them on every fold."""
    d = np.load(PROC / "data.npz", allow_pickle=True)
    W = np.asarray(d["W"], float)
    basic = np.column_stack([np.asarray(d["age"], float), np.asarray(d["height"], float)])
    # age and height are complete in this cohort; a missing value would otherwise silently poison a distance
    assert np.isfinite(basic).all(), "age/height must be complete for the phenotype distance"
    return W, basic

# ----------------------------------------------------------------------------- dynamic time warping

def dtw_pairs(A, B, band=None):
    """DTW distance for each row-pair (A[i], B[i]).  A, B: (P, C, L) arrays.  Vectorised over pairs and,
    inside the dynamic program, over anti-diagonals, so a whole distance matrix costs ~2L numpy calls.

    band: Sakoe-Chiba half-width in samples; None for an unconstrained warp.
    """
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)
    P, C, L = A.shape
    assert B.shape == A.shape
    # local cost: Euclidean distance over channels between every pair of time points
    cost = np.sqrt(((A[:, :, :, None] - B[:, :, None, :]) ** 2).sum(1))   # (P, L, L)
    if band is not None:
        i = np.arange(L)
        cost = np.where(np.abs(i[:, None] - i[None, :]) <= band, cost, np.inf)
    # D[i, j] for i + j = k is held at position i + 1 of a length-(L+2) array, so that positions 0 and
    # L+1 act as the out-of-range sentinels the three predecessors need.
    prev2 = np.full((P, L + 2), np.inf)    # D on anti-diagonal k-2
    prev1 = np.full((P, L + 2), np.inf)    # D on anti-diagonal k-1
    for k in range(0, 2 * L - 1):
        idx = np.arange(max(0, k - (L - 1)), min(k, L - 1) + 1)
        c = cost[:, idx, k - idx]
        # predecessors of (i, j): (i-1, j) and (i, j-1) lie on diagonal k-1, (i-1, j-1) on diagonal k-2
        best = np.minimum(np.minimum(prev1[:, idx], prev1[:, idx + 1]), prev2[:, idx])
        cur = np.full((P, L + 2), np.inf)
        cur[:, idx + 1] = c + (np.zeros(c.shape) if k == 0 else best)
        prev2, prev1 = prev1, cur
    return prev1[:, L]


def dtw_matrix(Wa, Wb, band=None, chunk=256, sym=False):
    """Full DTW distance matrix between the subjects of Wa (n, C, L) and of Wb (m, C, L)."""
    n, m = len(Wa), len(Wb)
    if sym:
        ii, jj = np.triu_indices(n, 1)
    else:
        ii, jj = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    out = np.zeros(len(ii))
    for s in range(0, len(ii), chunk):
        e = min(s + chunk, len(ii))
        out[s:e] = dtw_pairs(Wa[ii[s:e]], Wb[jj[s:e]], band)
    D = np.zeros((n, m))
    if sym:
        D[ii, jj] = out; D = D + D.T
    else:
        D[ii, jj] = out
    return D


# ----------------------------------------------------------------------------- k-medoids++

def kmedoids(D, k, seed=0, n_init=10, max_iter=300):
    """k-medoids on a precomputed distance matrix, with k-means++ style seeding ("k-medoids++").

    Returns the medoid row indices of the best (lowest total within-cluster distance) initialisation.
    """
    n = len(D)
    best = (np.inf, None)
    for r in range(n_init):
        g = np.random.default_rng(seed * 1000 + r)
        med = [int(g.integers(n))]
        for _ in range(k - 1):
            d2 = D[:, med].min(1) ** 2
            tot = d2.sum()
            med.append(int(g.choice(n, p=d2 / tot)) if tot > 0 else int(g.integers(n)))
        med = np.array(med)
        for _ in range(max_iter):
            lab = D[:, med].argmin(1)
            new = med.copy()
            for c in range(k):
                rows = np.flatnonzero(lab == c)
                if len(rows) == 0:
                    continue
                new[c] = rows[D[np.ix_(rows, rows)].sum(0).argmin()]
            if np.array_equal(np.sort(new), np.sort(med)):
                med = new
                break
            med = new
        cost = D[:, med].min(1).sum()
        if cost < best[0]:
            best = (cost, med)
    return best[1]


# ----------------------------------------------------------------------------- the fitted stages

class ImputeMean(BaseEstimator, TransformerMixin):
    """Mean imputation of the feature columns; column 0 (the row index) is passed through."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = np.nanmean(X[:, 1:], axis=0)
        self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float).copy()
        bad = np.isnan(X[:, 1:])
        X[:, 1:] = np.where(bad, np.broadcast_to(self.mean_, X[:, 1:].shape), X[:, 1:])
        return X


class ZScore(BaseEstimator, TransformerMixin):
    """z-score standardisation of the feature columns; column 0 is passed through."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mu_ = np.nanmean(X[:, 1:], axis=0)
        sd = np.nanstd(X[:, 1:], axis=0, ddof=0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float).copy()
        X[:, 1:] = (X[:, 1:] - self.mu_) / self.sd_
        return X


class Phenotype(BaseEstimator, TransformerMixin):
    """The paper's phenotype step, as an inductive map.

    fit(rows):  project those subjects' mean waveforms onto a channel PCA basis fitted on them (enough
                components for 80% cumulative variance, 2.3.2); form the DTW dissimilarity between their
                projected waveforms; add the basic-data (age, height) distance on a common scale
                (2.3.3, Table 2 "Raw gait signals + body measurement data (height, age)"); run
                k-medoids++ with k clusters and keep the medoid subjects.
    transform(any rows): project each subject's own waveform onto the stored basis, measure its DTW
                distance to each stored medoid, and assign it to the nearest one.

    k-medoids on a precomputed dissimilarity needs no embedding, so a held-out subject is placed by its own
    distances to the training medoids alone.  That is why this step has an honest out-of-sample extension
    where the MDS coordinates the paper also mentions would not: no held-out row enters the basis, the
    scale or the medoids.  The reconstruction is an assumption (fidelity F3): the paper gives the
    ingredients and their order but not the normalised stride length, the PCA orientation or how the
    waveform and basic-data distances were combined.
    """

    def __init__(self, k=4, var=0.80, band=None, seed=0, n_init=10):
        self.k, self.var, self.band, self.seed, self.n_init = k, var, band, seed, n_init

    # -- helpers -------------------------------------------------------------
    def _rows(self, X):
        return np.asarray(X, float)[:, 0].astype(int)

    def _project(self, rows):
        W, _ = arrays()
        return np.einsum("ncl,cd->ndl", W[rows], self.basis_)

    # -- sklearn API ---------------------------------------------------------
    def fit(self, X, y=None):
        rows = self._rows(X)
        f = _fit_phenotype(tuple(sorted(int(r) for r in rows)), self.k, self.var, self.band,
                           self.seed, self.n_init)
        for a, v in f.items():
            setattr(self, a, v)
        return self

    def assign(self, rows):
        """Place each of `rows` on the nearest stored medoid, using that subject's own waveform and basic
        data and nothing else.  Recomputed live; `transform` serves the same numbers from the cached fit."""
        check_is_fitted(self, "medoid_rows_")
        return _assign(self.basis_, self.medoid_rows_, self.basic_mu_, self.basic_sd_,
                       self.w_scale_, self.b_scale_, self.band, np.asarray(rows, int))

    def transform(self, X):
        X = np.asarray(X, float).copy()
        X[:, 0] = self.labels_all_[self._rows(X)]
        return X


def _assign(basis, medoid_rows, basic_mu, basic_sd, w_scale, b_scale, band, rows):
    """Nearest-medoid assignment.  Each row's distance uses only its own waveform and basic data and the
    stored medoids, so a row that was never in the fitting set still gets a legitimate placement."""
    W, basic = arrays()
    Z = np.einsum("ncl,cd->ndl", W[rows], basis)
    M = np.einsum("ncl,cd->ndl", W[medoid_rows], basis)
    Dw = dtw_matrix(Z, M, band=band)
    Bz = (basic[rows] - basic_mu) / basic_sd
    Mz = (basic[medoid_rows] - basic_mu) / basic_sd
    Db = np.sqrt(((Bz[:, None, :] - Mz[None, :, :]) ** 2).sum(-1))
    return (Dw / w_scale + Db / b_scale).argmin(1)


@MEMORY.cache
def _fit_phenotype(rows, k, var, band, seed, n_init):
    """The expensive half of Phenotype.fit, cached on disk by the exact set of fitting rows.

    The cache is keyed on `rows`, so a fit on the training rows of one fold can never be served to a fit
    that asked for a different set; nothing from a held-out row can reach a fit it was not given.
    """
    rows = np.asarray(rows, int)
    W, basic = arrays()
    Wf = W[rows]
    flat = Wf.transpose(0, 2, 1).reshape(-1, Wf.shape[1])          # (n*L, C) channel observations
    chan_mu = flat.mean(0)
    s, vt = np.linalg.svd(flat - chan_mu, full_matrices=False)[1:]
    ev = s ** 2 / max((s ** 2).sum(), 1e-300)
    d = int(np.searchsorted(np.cumsum(ev), var) + 1)
    v = vt[:d]
    basis = (v * np.sign(v[np.arange(d), np.abs(v).argmax(1)])[:, None]).T      # (C, d), sign-fixed

    Z = np.einsum("ncl,cd->ndl", Wf, basis)
    Dw = dtw_matrix(Z, Z, band=band, sym=True)
    B = basic[rows]
    basic_mu = B.mean(0)
    bsd = B.std(0, ddof=0)
    basic_sd = np.where(bsd > 0, bsd, 1.0)
    Bz = (B - basic_mu) / basic_sd
    Db = np.sqrt(((Bz[:, None, :] - Bz[None, :, :]) ** 2).sum(-1))
    # the two dissimilarities are put on one scale before being added; the paper does not say how
    w_scale = Dw.max() if Dw.max() > 0 else 1.0
    b_scale = Db.max() if Db.max() > 0 else 1.0
    med = kmedoids(Dw / w_scale + Db / b_scale, k, seed=seed, n_init=n_init)
    # order the phenotypes by mean projected waveform, so a cluster's label does not depend on the seeding
    order = np.argsort([Z[m].mean() for m in med])
    medoid_rows = rows[med[order]]
    # the fitted map applied to every subject once, so that repeating it for each grid configuration costs
    # nothing; held-out subjects are placed by the stored medoids exactly as in `assign`
    labels_all = _assign(basis, medoid_rows, basic_mu, basic_sd, float(w_scale), float(b_scale),
                         band, np.arange(len(W)))
    return dict(basis_=basis, chan_mu_=chan_mu, n_components_=d, basic_mu_=basic_mu, basic_sd_=basic_sd,
                w_scale_=float(w_scale), b_scale_=float(b_scale),
                medoid_rows_=medoid_rows, fit_rows_=rows, labels_all_=labels_all)


class PerGroup(BaseEstimator, ClassifierMixin):
    """One copy of `base` fitted inside each phenotype; column 0 of X routes a subject to its copy.

    A phenotype with a single class among its training rows, or with no training rows at all, falls back
    to the majority class of all training rows; that is recorded in `fallback_` rather than hidden.
    """

    def __init__(self, base=None, k=4):
        self.base, self.k = base, k

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        g = X[:, 0].astype(int)
        self.classes_ = np.unique(y)
        self.prior_ = int(np.bincount(y, minlength=2).argmax())
        self.models_, self.fallback_ = {}, []
        for c in range(self.k):
            m = g == c
            if m.sum() < 2 or len(np.unique(y[m])) < 2:
                self.fallback_.append(c)
                continue
            e = clone(self.base)
            e.fit(X[m][:, 1:], y[m])
            self.models_[c] = e
        return self

    def _each(self, X, kind):
        X = np.asarray(X, float)
        g = X[:, 0].astype(int)
        out = np.full(len(X), float(self.prior_))
        for c, e in self.models_.items():
            m = g == c
            if not m.any():
                continue
            if kind == "proba":
                p = e.predict_proba(X[m][:, 1:])
                out[m] = p[:, list(e.classes_).index(1)] if 1 in list(e.classes_) else 0.0
            else:
                out[m] = e.predict(X[m][:, 1:])
        return out

    def predict(self, X):
        return self._each(X, "pred").astype(int)

    def predict_proba(self, X):
        p = self._each(X, "proba")
        return np.column_stack([1 - p, p])
