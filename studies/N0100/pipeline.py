"""N0100 (doi:10.1126/science.aea9795): dataset-wide syllable scaling, non-negative TCA, random forest.

Two fitted steps precede the behavioural clock.

1. `ScaleSyllables` - "Usage traces for each behavioral syllable were normalized to range between zero and one
   across the whole dataset" (Material and methods / TCA). The minimum and the maximum of each of the 100
   syllables are statistics of the whole set of fish-days, so a held-out animal's own recordings help fix them.

2. `NonNegCP` - "Non-negative TCA models were trained using the 100 behavioral syllables binned at 10 min
   resolution for all animals and all days of recording" (same section). The decomposition has one factor
   matrix per mode: time-of-day (144), behavioural syllable (100) and age factor (one row per fish-day).

   **How an animal that was not in the decomposition is placed in the training factors.** The age-factor mode
   is the sample mode: its rows are free, one per fish-day, and nothing in the model ties the rows of one
   animal to those of another. The time-of-day and syllable factors are the shared structure ("Time-of-day and
   behavioral-syllable factors constitute structure that is common across all days in the dataset"). A fish-day
   that was not in the fit therefore enters by holding those two factors fixed at their fitted values and
   solving only its own 45 age-factor loadings:

       min_{w >= 0} || vec(X_day) - (A_time (x) B_syllable) w ||_2 ,

   a non-negative least-squares problem in 45 unknowns against the 14,400-row Khatri-Rao product of the two
   fixed factors. The authors' decomposition is non-negative, so the loadings are solved by non-negative
   least squares, not by ordinary least squares: `rba4.steps.CP` extends a decomposition with
   `np.linalg.lstsq`, which here would return the unconstrained solution, whose negative loadings are outside
   the model's own parameter space (`tests/test_N0100.py` builds a case where it does). `_hals_loadings` is the
   same HALS coordinate-descent update that `tensortools.ncp_hals` applies to this factor while the other two
   are held fixed; it was checked against `scipy.optimize.nnls` on random problems of this shape and agrees to
   within 7e-3 in the loadings and 2e-6 in relative residual, while being fast enough to run on all 17,747
   fish-days.

   The fitted samples are re-solved the same way, so that the only difference between a training row and a
   held-out row is whether it was in the fit at all.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

RANK, TIME_BINS, N_SYLL = 45, 144, 100


class ScaleSyllables(BaseEstimator, TransformerMixin):
    """Per-syllable min-max to [0, 1] over every (fish-day, time-bin) of the fitting rows.

    This is a *fitted* step: the two constants per syllable come from the fitting rows, not from the row being
    transformed. Rows transformed after the fit are not clipped, so a held-out day may fall outside [0, 1]."""

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.min_ = X.min(axis=(0, 1)).astype(np.float32)
        self.max_ = X.max(axis=(0, 1)).astype(np.float32)
        self.range_ = np.where(self.max_ > self.min_, self.max_ - self.min_, np.float32(1))
        return self

    def transform(self, X):
        return ((np.asarray(X, np.float32) - self.min_) / self.range_).astype(np.float32)


def _ktensor(factors):
    from tensortools.tensors import KTensor
    return KTensor([np.ascontiguousarray(f, dtype=float) for f in factors])


def _hals_loadings(K, Y, n_iter=300, tol=1e-9, seed=0):
    """min_{W >= 0} ||Y - W K^T||_F by HALS coordinate descent; Y is (n, prod of the other modes)."""
    G = K.T @ K
    B = Y @ K
    d = np.maximum(np.diag(G), 1e-12)
    W = np.maximum(B / d, 0.0)
    prev = None
    for _ in range(n_iter):
        for r in range(K.shape[1]):
            W[:, r] = np.maximum(W[:, r] + (B[:, r] - W @ G[:, r]) / d[r], 0.0)
        obj = float(np.einsum("ij,ij->", W @ G, W) - 2 * np.einsum("ij,ij->", W, B))
        if prev is not None and prev - obj <= tol * max(abs(obj), 1.0):
            break
        prev = obj
    return W


class NonNegCP(BaseEstimator, TransformerMixin):
    """Non-negative CP / TCA with the sample mode first: X is (sample, time-bin, syllable).

    `tol`, `max_iter` and `init` are tensortools' own defaults for `ncp_hals` unless given.
    `transform` returns the sample's own non-negative loadings in the fitted factors (see the module docstring).
    """

    def __init__(self, rank=RANK, random_state=0, tol=1e-5, max_iter=500, chunk=4000):
        self.rank, self.random_state, self.tol, self.max_iter, self.chunk = rank, random_state, tol, max_iter, chunk

    def fit(self, X, y=None):
        from tensortools import ncp_hals
        X = np.asarray(X, float)
        r = ncp_hals(X, self.rank, random_state=self.random_state, init="rand",
                     tol=self.tol, max_iter=self.max_iter, verbose=False)
        f = [np.asarray(a, float) for a in r.factors]
        self.factors_ = f                     # [sample, time, syllable]
        self.obj_ = float(r.obj)              # normalised reconstruction error of tensortools
        self.n_iter_ = len(r.obj_hist)
        self.K_ = np.einsum("tr,sr->tsr", f[1], f[2]).reshape(f[1].shape[0] * f[2].shape[0], self.rank)
        return self

    def transform(self, X):
        X = np.asarray(X)
        out = np.empty((len(X), self.rank))
        for i in range(0, len(X), self.chunk):
            Y = X[i:i + self.chunk].reshape(len(X[i:i + self.chunk]), -1).astype(float)
            out[i:i + self.chunk] = _hals_loadings(self.K_, Y)
        return out
