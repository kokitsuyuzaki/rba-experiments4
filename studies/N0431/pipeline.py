"""N0431 (doi:10.1530/erc-10-0235): the fitted steps of the PR-dependent-gene sample prediction.

Working matrix: the background-corrected PM probe intensities of the 37 HG-U133 Plus 2.0 arrays of
GSE10971, 604,258 probes by 37 arrays, with samples as rows (studies/N0431/prepare.R).  The background
correction is affy's own `bg.correct(method = "rma")`, computed from each array's own intensities alone, so
it is a per-sample transform, held fixed in every condition and applied once, outside them.

Steps, in the paper's order (Materials and methods > Gene expression analysis):

  rma      the two cross-array parts of RMA, the quantile normalisation and the median-polish
           summarisation: "Expression data for each set of patients under consideration were normalised in
           GeneSpringGX independently using the RMA algorithm as well as to the median expression value of
           each gene across all samples"                                                               (L2)
  centre   the second half of that sentence: each gene centred on its median over all samples of the
           analysis set                                                                                (L2)
  est      "the supervised, shrunken centroid class prediction method (prediction analysis of microarrays
           (PAM); Tibshirani et al. 2002) found in the pamr (v1.44) package", at "a fixed threshold of 0
           for the shrinkage factor ... in order to use all the probes under consideration"

Both fitted steps use the expression values alone and no sample's class, so this paper isolates
*unsupervised* preprocessing with nothing else attached: there is no feature selection (the gene lists come
from Jacobsen et al. 2005, an external publication), and no shrinkage threshold is chosen (it is fixed at
zero), so no supervised step and no selection on the reporting cross-validation can contribute.

`Rma` is the same class as studies/N0419/pipeline.py, which documents the out-of-sample extension and the
agreement with affy::rma(); it is repeated here so that each study stands on its own files.

The median centring is a no-op for PAM, by algebra, not by measurement
----------------------------------------------------------------------
PAM's discriminant is sum_j (x_j - centroid_kj)^2 / (s_j + s0)^2 - 2 log pi_k.  Subtracting a per-gene
constant from every row shifts x_j and every class centroid by the same amount and leaves the pooled
within-class standard deviations s_j unchanged, so the discriminant does not move.  That holds whichever
rows the medians were taken over, so conditions that differ only in the fit scope of `centre` must agree to
floating-point error.  `tests/test_N0431.py` checks it and `run.py` measures it; the conditions are run
anyway rather than argued away, but the zero is a property of the estimator and not an empirical finding.
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

__all__ = ["Rma", "MedianCentre", "Pam", "median_polish", "quantile_reference", "quantile_apply"]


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



# --------------------------------------------------------------------------- the median centring
class MedianCentre(BaseEstimator, TransformerMixin):
    """Centre each gene on its median over the fitting rows."""

    def fit(self, X, y=None):
        self.median_ = np.median(np.asarray(X, float), axis=0)
        return self

    def transform(self, X):
        return np.asarray(X, float) - self.median_


# --------------------------------------------------------------------------- PAM shrunken centroids
def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


class Pam(BaseEstimator, ClassifierMixin):
    """Tibshirani's nearest shrunken centroids, as pamr.train/pamr.predict with offset.percent = 50.

    At `threshold = 0` -- the paper's setting -- the shrunken centroids are the class means and every
    feature takes part, which is what "a fixed threshold of 0 for the shrinkage factor was used" means.
    """

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, p = X.shape
        k = len(self.classes_)
        nk = np.array([(y == c).sum() for c in self.classes_], float)
        mk = np.array([[(X[y == c]).mean(0)] for c in self.classes_]).reshape(k, p)
        ss = sum(((X[y == c] - mk[i]) ** 2).sum(0) for i, c in enumerate(self.classes_))
        s = np.sqrt(ss / max(n - k, 1))
        self.s0_ = float(np.median(s))
        self.s_ = s
        self.xbar_ = X.mean(0)
        m = np.sqrt(np.maximum(1.0 / nk - 1.0 / n, 0.0))
        d = (mk - self.xbar_) / (m[:, None] * (s + self.s0_))
        self.centroid_ = self.xbar_ + m[:, None] * (s + self.s0_) * soft(d, self.threshold)
        self.prior_ = nk / n
        self.n_used_ = int((np.abs(soft(d, self.threshold)).sum(0) > 0).sum())
        return self

    def discriminant(self, X):
        X = np.asarray(X, float)
        w = (self.s_ + self.s0_) ** 2
        return np.stack([(((X - c) ** 2) / w).sum(1) - 2.0 * np.log(pi)
                         for c, pi in zip(self.centroid_, self.prior_)], axis=1)

    def predict(self, X):
        return self.classes_[np.argmin(self.discriminant(X), axis=1)]

    def predict_proba(self, X):
        d = self.discriminant(X)
        e = np.exp(-0.5 * (d - d.min(1, keepdims=True)))
        return e / e.sum(1, keepdims=True)
