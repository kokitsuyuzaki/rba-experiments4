"""P0783: the Relief feature ranking as a fittable step.

"Relief was first applied to the entire dataset to rank features by importance. An algorithm was subsequently
trained and tested via stratified 10-fold cross-validation using scikit-learn default hyperparameters and the
top-ranked feature, the top 1 + 2 features, the top 1 + 2 + 3 features, and so on." (Methods, Model evaluation)

skrebate's ReliefF with its default settings (n_neighbors=100, discrete_threshold=10) reproduces the authors'
published class 1 ranking exactly, so that is the implementation used; see notes.md.

A ranking depends only on the rows it is fitted on, while the number of features kept is a grid parameter, so
the same ranking is wanted many times per fold. `_rank` therefore keeps the importances in a directory cache
keyed by the bytes of the fitting rows; a run with a cold cache gives the same numbers, only slower.

`FastReliefF` replaces one method of skrebate's class, the nearest-neighbour search, which is a Python loop
over every pair of samples and takes about four fifths of the running time; the distance matrix and the whole
of the scoring are skrebate's own code, untouched. tests/test_P0783.py checks that the scores it returns are
bit-identical to skrebate's on subsamples of this paper's data.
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
