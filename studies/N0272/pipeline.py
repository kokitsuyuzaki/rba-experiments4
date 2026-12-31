"""N0272: the fitted steps of the paper's pipeline, as transformers that can be fitted on one set of
samples and applied to another.

QuantileNorm stands in for minfi's preprocessQuantile.  The deposit holds beta values, not the Red and
Green channel intensities preprocessQuantile needs, and it cannot be stratified by probe design type
from beta values alone, so this is a plain across-sample quantile normalisation of the beta matrix:
the same kind of step, fitted the same way, and an assumption recorded in meta.yaml.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier

SD_CUT = 0.4
BORUTA_ITER = 30


class QuantileNorm(BaseEstimator, TransformerMixin):
    """Quantile normalisation across samples: the reference is the mean of the sorted fitting rows."""
    def fit(self, X, y=None):
        Z = np.sort(np.asarray(X, np.float32), axis=1)
        self.ref_ = Z.mean(0); return self

    def transform(self, X):
        X = np.asarray(X, np.float32)
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            out[i, np.argsort(X[i], kind="stable")] = self.ref_   # rank r of row i takes ref_[r]
        return out


class Logit2(BaseEstimator, TransformerMixin):
    """beta -> M = log2(beta / (1 - beta)); a per-value transform, so it is never a leaking step."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        b = np.clip(np.asarray(X, np.float32), 1e-4, 1 - 1e-4)
        return np.log2(b / (1 - b))


class SdKeep(BaseEstimator, TransformerMixin):
    """Probes whose standard deviation over the fitting rows exceeds the cutoff."""
    def __init__(self, cut=SD_CUT, min_k=200):
        self.cut, self.min_k = cut, min_k

    def fit(self, X, y=None):
        s = np.asarray(X, np.float32).std(0, ddof=1)
        m = s > self.cut
        if m.sum() < self.min_k:
            m = np.zeros(len(s), bool); m[np.argsort(-s)[:self.min_k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]


class BorutaSelect(BaseEstimator, TransformerMixin):
    """boruta on the fitting rows, as in the paper's feature pre-selection; falls back to the top
    |t| probes if Boruta confirms none, so that a fold always has features."""
    def __init__(self, max_iter=BORUTA_ITER, n_estimators=100, random_state=0, min_k=10):
        self.max_iter, self.n_estimators, self.random_state, self.min_k = max_iter, n_estimators, random_state, min_k

    def fit(self, X, y):
        # Boruta 0.3 is the version the paper cites ("the boruta package (v. 0.3)"), and it still
        # writes dtype=np.int / np.float / np.bool, which numpy 2 removed.  Restoring the three
        # aliases runs the authors' own package unmodified; nothing else here depends on them.
        for name, t in (("int", int), ("float", float), ("bool", bool)):
            if not hasattr(np, name):
                setattr(np, name, t)
        from boruta import BorutaPy
        X = np.asarray(X, np.float32); y = np.asarray(y)
        rf = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=5, n_jobs=1,
                                    class_weight="balanced", random_state=self.random_state)
        b = BorutaPy(rf, n_estimators=self.n_estimators, max_iter=self.max_iter,
                     random_state=self.random_state, verbose=0)
        b.fit(X, y)
        m = np.asarray(b.support_, bool)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            from scipy import stats
            a, c = X[y == np.unique(y)[0]], X[y == np.unique(y)[1]]
            t = np.nan_to_num(np.abs(stats.ttest_ind(a, c, equal_var=False).statistic))
            m = np.zeros(X.shape[1], bool); m[np.argsort(-t)[:self.min_k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]
