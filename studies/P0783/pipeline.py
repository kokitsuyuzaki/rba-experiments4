"""P0783: the Relief feature ranking as a fittable step.

"Relief was first applied to the entire dataset to rank features by importance. An algorithm was subsequently
trained and tested via stratified 10-fold cross-validation using scikit-learn default hyperparameters and the
top-ranked feature, the top 1 + 2 features, the top 1 + 2 + 3 features, and so on." (Methods, Model evaluation)

skrebate's ReliefF with its default settings (n_neighbors=100, discrete_threshold=10) reproduces the authors'
published class 1 ranking exactly, so that is the implementation used; see notes.md.

A ranking depends only on the rows it is fitted on, while the number of features kept is a grid parameter, so
the same ranking is wanted many times per fold. `_rank` therefore keeps the importances in a directory cache
keyed by the bytes of the fitting rows; a run with a cold cache gives the same numbers, only slower.

`FastReliefF` replaces two methods of skrebate's class with array computations of the same quantities: the
nearest-neighbour search, a Python loop over every pair of samples, and the scoring, which skrebate calls once
per (sample, feature) pair -- 1.6 million calls here, and about nine tenths of its running time. Everything
before those two steps, the feature typing and the distance matrix, is skrebate's own code untouched, and the
class falls back to skrebate's own methods for anything but a binary target without missing values.
tests/test_P0783.py checks that the feature importances agree with skrebate's on subsamples of this paper's
data; the neighbour sets are identical and the scores differ only in the order floating-point sums are taken.
"""
import hashlib, os, sys, tempfile
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from skrebate import ReliefF

CACHE = Path(os.environ.get("RBA4_P0783_CACHE", "/data/rba4/tmp/P0783_relief"))


class FastReliefF(ReliefF):
    """skrebate's ReliefF with the per-instance neighbour loop replaced by an equivalent array computation."""

    def _find_neighbors(self, inst):
        if getattr(self, "_nn_for", None) is not self._distance_array:
            self._nn_for, self._nn = self._distance_array, self._all_neighbors()
        return self._nn[inst]

    def _all_neighbors(self, chunk=256):
        """The same sets skrebate's loop builds: walking the distances in increasing order, keep the first
        n_neighbors samples of the instance's own class and the first n_neighbors of any other class."""
        D, y, k = self._distance_array, np.asarray(self._y), self.n_neighbors
        n, out = D.shape[0], []
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            B = np.array(D[s:e], dtype=float)
            B[np.arange(e - s), np.arange(s, e)] = float(sys.maxsize)   # never pick the instance itself
            O = np.argsort(B, axis=1)                                   # same ordering as the loop's argsort
            hit = y[O] == y[s:e, None]
            keep = np.where(hit, np.cumsum(hit, axis=1, dtype=np.int64),
                            np.cumsum(~hit, axis=1, dtype=np.int64)) <= k
            out += [O[r][keep[r]] for r in range(e - s)]
        return out

    def _run_algorithm(self):
        """skrebate's ReliefF score for every feature, summed over samples instead of over 1.6 million calls.

        For each sample and feature it is (-sum over the k nearest hits + sum over the k nearest misses of the
        feature difference), each sum divided by its own count, and the total divided by the sample count; the
        difference is 1 for an unequal categorical value, and for a continuous one 1 when the absolute
        difference exceeds the feature's standard deviation and the difference over the feature's range
        otherwise (skrebate's `ramp_vec`, whose standard-deviation arm applies when the features are mixed)."""
        if self._class_type != "binary" or self._missing_data_count > 0 or self.weight_final_scores:
            return super()._run_algorithm()                       # anything unusual: skrebate's own code
        X, y, n = self._X, np.asarray(self._y), self._datalen
        NN = self._all_neighbors()
        L = max(len(v) for v in NN)
        idx, ok = np.zeros((n, L), np.int64), np.zeros((n, L), bool)
        for i, v in enumerate(NN):
            idx[i, : len(v)], ok[i, : len(v)] = v, True
        hit = ok & (y[idx] == y[:, None])
        miss = ok & ~(y[idx] == y[:, None])
        ch, cm = hit.sum(1).astype(float), miss.sum(1).astype(float)
        scores = np.empty(X.shape[1])
        for f, h in enumerate(self._headers):
            kind, _, _, rng, sd = self.attr[h]
            xi, xj = X[:, f][:, None], X[idx, f]
            if kind == "continuous":
                raw = np.abs(xi - xj)
                d = np.where(raw > sd, 1.0, raw / rng) if self.data_type == "mixed" else raw / rng
            else:
                d = (xj != xi).astype(float)
            a = np.divide(-(d * hit).sum(1), ch, out=np.zeros(n), where=ch > 0)
            b = np.divide((d * miss).sum(1), cm, out=np.zeros(n), where=cm > 0)
            scores[f] = (a + b).sum() / n
        return scores


def _rank(X, y, n_neighbors):
    h = hashlib.sha256(np.ascontiguousarray(X, float).tobytes() + np.ascontiguousarray(y).tobytes()
                       + str(n_neighbors).encode()).hexdigest()[:32]
    f = CACHE / f"{h}.npy"
    if f.exists():
        try:
            return np.load(f)
        except Exception:
            pass
    from skrebate import ReliefF
    w = ReliefF(n_neighbors=n_neighbors, n_jobs=1).fit(np.asarray(X, float), np.asarray(y)).feature_importances_
    CACHE.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE, suffix=".npy")
    with os.fdopen(fd, "wb") as fh:
        np.save(fh, w)
    os.replace(tmp, f)                      # atomic, so parallel workers cannot read a half-written file
    return w


class ReliefRank(BaseEstimator, TransformerMixin):
    """Keep the `k` features ReliefF ranks highest on the fitting rows."""

    def __init__(self, k=1, n_neighbors=100):
        self.k, self.n_neighbors = k, n_neighbors

    def fit(self, X, y):
        self.w_ = _rank(X, y, self.n_neighbors)
        self.order_ = np.argsort(-self.w_, kind="stable")
        self.mask_ = np.zeros(len(self.w_), bool)
        self.mask_[self.order_[: max(1, int(self.k))]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
