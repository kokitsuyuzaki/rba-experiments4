"""N0419 (doi:10.1016/j.placenta.2008.09.015): the three fitted steps of the preeclampsia CVS analysis.

Working matrix: the background-corrected PM probe intensities of the twelve HG-U133 Plus 2.0 arrays,
604,258 probes by 12 arrays, with samples as rows (studies/N0419/prepare.R).  The background correction is
affy's own `bg.correct(method = "rma")`, computed from each array's own intensities alone, so it is a
per-sample transform and is applied once, outside the conditions.

Steps, in the paper's order:

  rma    the two cross-array parts of RMA -- the quantile normalisation and the median-polish
         summarisation -- "Robust Multi-array Average (RMA) normalization in RMA-BRB-Array Tools [23]
         resulted in a coefficient of variation of 0.001" (Results > Microarray data)                  (L2)
  j5     "Naive Bayes prediction models were evaluated using leave-one-out cross-validation (LOOCV) in
         caGEDA [24] with the J5 test used for feature selection" (Methods > Prediction Modeling)      (L1)
  est    Gaussian naive Bayes

and the J5 score threshold, which fixes how many genes the model gets, is read off the same
leave-one-out curve that reports the accuracy: "The models with lowest achieved classification error (ACE)
found at the highest threshold (smallest number of genes) were preferred."                             (L6)

Out-of-sample extension of RMA
------------------------------
`Rma.fit` learns, from the fitting arrays only, (i) the quantile reference distribution -- the mean of the
sorted intensity vectors -- and (ii) one probe affinity per PM probe, the row effect of Tukey's median
polish on log2 of the quantile-normalised probe-by-array matrix of that probe set.  `Rma.transform` maps any
array's ranks onto the stored reference and then summarises probe set g of array j as

    median over probes i in g of ( log2 x_ij - affinity_i ),

which is the chip effect the median polish estimates, computed with the probe effects held fixed.  This is
the extension frozen RMA uses for a single array against a stored reference, and it is defined for an array
the fit never saw.  On the fitting arrays themselves it agrees with affy::rma() to about 0.001 log2 units
(`run.py` prints the check), so condition A is the published normalisation and condition B is the same
estimator refitted on eleven arrays.

The J5 test
-----------
caGEDA's J5 scores gene g by its between-class mean difference relative to the average such difference over
all genes, J5_g = |m1_g - m2_g| / mean_h |m1_h - m2_h|, and keeps the genes above a threshold; the paper's
preferred model is reported "with a J5 score of 8".  A J5 threshold is therefore a scaled mean-difference
cutoff, so its ranking is the ranking by |mean difference| and only the cutoff depends on the whole matrix.
`J5Select` implements exactly that, and `n_selected_` records how many genes the threshold kept.
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["Rma", "J5Select", "j5_scores", "median_polish", "quantile_reference", "quantile_apply"]


# --------------------------------------------------------------------------- RMA, fitted and applied
def quantile_reference(X: np.ndarray) -> np.ndarray:
    """Mean of the sorted intensity vectors of the fitting arrays (rows)."""
    return np.sort(np.asarray(X, float), axis=1).mean(0)


def quantile_apply(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map each row's ranks onto the reference distribution; ties take the average reference value."""
    X = np.asarray(X, float)
    out = np.empty_like(X)
    n = X.shape[1]
    grid = np.arange(n, dtype=float)
    for i in range(X.shape[0]):
        o = np.argsort(X[i], kind="stable")
        v = X[i][o]
        # average the reference over each run of tied intensities, as normalize.quantiles does
        start = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
        stop = np.r_[start[1:], n]
        csum = np.r_[0.0, np.cumsum(ref)]
        mean_ref = (csum[stop] - csum[start]) / (stop - start)
        r = np.repeat(mean_ref, stop - start)
        out[i, o] = r
    del grid
    return out


def median_polish(M: np.ndarray, n_iter: int = 10, eps: float = 0.01):
    """Tukey's median polish on (groups, probes, arrays); returns (overall+col effects, row effects).

    M is log2 data.  Returns `chip` of shape (groups, arrays) -- the RMA expression values of those probe
    sets on the fitting arrays -- and `probe` of shape (groups, probes) -- the probe affinities.

    The order of the four moves, the ten-iteration cap and the stopping rule |1 - old/new| < 0.01 on the
    sum of absolute residuals are affy's `median_polish_no_copy`, and the whole block is iterated at once
    with each probe set frozen at the iteration where that rule fires for it.  The stopping rule is not a
    detail: run to convergence instead and the summaries drift from affy::rma() by about 0.014 log2 units
    rather than 0.006, because median polish is stopped early by design.
    """
    z = np.array(M, float, copy=True)
    g, p, n = z.shape
    r = np.zeros((g, p))
    c = np.zeros((g, n))
    t = np.zeros(g)
    old = np.zeros(g)
    active = np.ones(g, bool)
    for _ in range(n_iter):
        if not active.any():
            break
        a = active.astype(float)[:, None]
        d = np.median(z, axis=2) * a
        z -= d[:, :, None]
        r += d
        d = np.median(c, axis=1) * a[:, 0]
        c -= d[:, None]
        t += d
        d = np.median(z, axis=1) * a
        z -= d[:, None, :]
        c += d
        d = np.median(r, axis=1) * a[:, 0]
        r -= d[:, None]
        t += d
        new = np.abs(z).sum((1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            conv = (new == 0.0) | (np.abs(1.0 - old / np.where(new == 0.0, 1.0, new)) < eps)
        active &= ~conv
        old = new
    return t[:, None] + c, r


_CACHE: dict = {}


class Rma(BaseEstimator, TransformerMixin):
    """The cross-array half of RMA: quantile normalisation, then median-polish summarisation.

    `groups` is a list of (probeset_names, probe_row_indices) blocks, each block holding the probe sets
    that have the same number of probes, so that the median polish runs on one 3-D array per block.
    `order` gives the position of each probe set in the output columns.
    """

    def __init__(self, groups=None, n_sets=0, order=None, cache=True):
        self.groups, self.n_sets, self.order, self.cache = groups, n_sets, order, cache

    # the fit depends only on the fitting rows, so the same rows give the same fit; the inner
    # cross-validation of condition B asks for the same eleven-array fit many times over
    def _key(self, X):
        h = hashlib.blake2b(np.ascontiguousarray(X, np.float32).tobytes(), digest_size=16).hexdigest()
        return (X.shape, h)

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        key = self._key(X) if self.cache else None
        if key is not None and key in _CACHE:
            self.ref_, self.affinity_ = _CACHE[key]
            return self
        self.ref_ = quantile_reference(X)
        Q = np.log2(np.maximum(quantile_apply(X, self.ref_), 1e-8))
        aff = np.empty(X.shape[1])
        for _, rows in self.groups:
            blk = Q[:, rows.ravel()].reshape(len(X), *rows.shape)      # (arrays, sets, probes)
            _, r = median_polish(np.moveaxis(blk, 0, 2))               # (sets, probes, arrays)
            aff[rows.ravel()] = r.ravel()
        self.affinity_ = aff
        if key is not None:
            _CACHE[key] = (self.ref_, self.affinity_)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Q = np.log2(np.maximum(quantile_apply(X, self.ref_), 1e-8)) - self.affinity_
        out = np.empty((len(X), self.n_sets))
        for pos, rows in self.groups:
            blk = Q[:, rows.ravel()].reshape(len(X), *rows.shape)      # (arrays, sets, probes)
            out[:, pos] = np.median(blk, axis=2)
        return out


# --------------------------------------------------------------------------- the J5 screen
def j5_scores(X: np.ndarray, y) -> np.ndarray:
    """caGEDA's J5, signed: between-class mean difference / the average |mean difference| over all genes.

    The sign is (second class in sorted label order) minus (first), which for this study is PE minus
    control.  Table 2 of the paper prints signed J5 scores on exactly this scale and the selection reads
    "a J5 score of 8" as a cutoff on the magnitude, so `J5Select` thresholds |J5|.
    """
    X = np.asarray(X, float)
    y = np.asarray(y)
    c = np.unique(y)
    assert len(c) == 2, "the J5 test compares two classes"
    d = X[y == c[1]].mean(0) - X[y == c[0]].mean(0)
    m = np.abs(d).mean()
    return d / m if m > 0 else np.zeros_like(d)


class J5Select(BaseEstimator, TransformerMixin):
    """Keep the genes whose |J5| reaches `threshold`; never fewer than `min_k`."""

    def __init__(self, threshold=8.0, min_k=2):
        self.threshold, self.min_k = threshold, min_k

    def fit(self, X, y):
        s = j5_scores(X, y)
        m = np.abs(s) >= self.threshold
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(len(s), bool)
            m[np.argsort(-np.abs(s), kind="stable")[: self.min_k]] = True
        self.j5_, self.mask_ = s, m
        self.n_selected_ = int(m.sum())
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
