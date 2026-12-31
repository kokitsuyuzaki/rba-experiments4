"""N0208 (doi:10.1007/s12672-026-04505-3): ComBat harmonisation, limma DEGs on the training series, then a
feature-selector + classifier pair chosen out of a candidate list by its AUC.

The matrix handed to the pipeline carries the batch (series) code in column 0 so that ComBat can be fitted on
one set of samples and applied to another, and so that the differential-expression step can restrict itself
to the training series (GSE32863) exactly as the paper does.  ComBatKeep passes the batch code through;
DEGSelect consumes it and returns genes only.

ComBat and the selector are fitted many times on exactly the same rows while the grid walks over the other
member of the pair, so both memoise their fitted state on a digest of (rows, labels, parameters).  The fit is
deterministic given those, so the cache changes nothing but the running time.
"""
import hashlib
from collections import OrderedDict
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from rba4.steps import ComBat, bh, limma_p

_CACHE, _CACHE_MAX = OrderedDict(), 16


def _memo(obj, X, y, fit):
    """Fit once per (class, parameters, rows, labels); replay the fitted attributes afterwards."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(X, dtype=np.float64).data)
    h.update(np.ascontiguousarray(np.asarray(y)).tobytes())
    h.update(repr((type(obj).__name__, sorted(obj.get_params().items()))).encode())
    k = h.digest()
    hit = _CACHE.get(k)
    if hit is None:
        fit()
        _CACHE[k] = {a: v for a, v in obj.__dict__.items() if a.endswith("_")}
        while len(_CACHE) > _CACHE_MAX: _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(k)
        for a, v in hit.items(): setattr(obj, a, v)
    return obj


class ComBatKeep(ComBat):
    """Parametric ComBat that leaves the batch code in column 0 of the output."""
    def fit(self, X, y=None):
        return _memo(self, X, np.zeros(1), lambda: ComBat.fit(self, X, y))

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :1], super().transform(X)])


class DEGSelect(BaseEstimator, TransformerMixin):
    """limma moderated t on the training series only; BH-adjusted p < alpha and |log2 fold change| >= lfc.

    Column 0 of the input is the batch code; the output has it removed.
    """
    def __init__(self, train_batch=0.0, alpha=0.05, lfc=1.0, min_k=20):
        self.train_batch, self.alpha, self.lfc, self.min_k = train_batch, alpha, lfc, min_k

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        m = X[:, 0] == self.train_batch
        D, yy = X[m, 1:], y[m]
        if len(np.unique(yy)) < 2:                       # degenerate fold: keep everything
            self.mask_ = np.ones(D.shape[1], bool); self.p_ = np.ones(D.shape[1]); return self
        p = limma_p(D, yy); q = bh(p)
        a, b = D[yy == np.unique(yy)[0]], D[yy == np.unique(yy)[1]]
        lfc = np.abs(a.mean(0) - b.mean(0))              # the matrix is already on the log2 scale
        mask = (q < self.alpha) & (lfc >= self.lfc)
        if mask.sum() < self.min_k:
            o = np.argsort(p, kind="stable"); mask = np.zeros(D.shape[1], bool); mask[o[: self.min_k]] = True
        self.p_, self.q_, self.lfc_, self.mask_ = p, q, lfc, mask
        return self

    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, 1:][:, self.mask_]


def _importance(kind, X, y, seed):
    if kind == "rf":
        return RandomForestClassifier(100, random_state=seed, n_jobs=1).fit(X, y).feature_importances_
    if kind == "lasso":
        m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=2000).fit(X, y)
        return np.abs(m.coef_).ravel()
    if kind == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.3, tree_method="hist",
                          random_state=seed, n_jobs=1, verbosity=0).fit(X, y)
        return np.asarray(m.feature_importances_, float)
    raise ValueError(kind)


class Selector(BaseEstimator, TransformerMixin):
    """The first algorithm of the pair: the k features with the largest importance."""
    def __init__(self, kind="rf", k=4, random_state=0): self.kind, self.k, self.random_state = kind, k, random_state

    def fit(self, X, y):
        def go():
            Z = np.asarray(X, float); imp = _importance(self.kind, Z, np.asarray(y), self.random_state)
            k = min(self.k, Z.shape[1]); o = np.argsort(-imp, kind="stable")[:k]
            self.mask_ = np.zeros(Z.shape[1], bool); self.mask_[o] = True; self.imp_ = imp
        return _memo(self, X, y, go)

    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]


class Model(BaseEstimator, ClassifierMixin):
    """The second algorithm of the pair."""
    def __init__(self, kind="nb", random_state=0): self.kind, self.random_state = kind, random_state

    def _make(self):
        if self.kind == "nb": return GaussianNB()
        if self.kind == "rf": return RandomForestClassifier(200, random_state=self.random_state, n_jobs=1)
        if self.kind == "svm": return SVC(kernel="rbf", probability=False, random_state=self.random_state)
        if self.kind == "lda": return LinearDiscriminantAnalysis()
        raise ValueError(self.kind)

    def fit(self, X, y):
        self.est_ = self._make().fit(np.asarray(X, float), np.asarray(y)); self.classes_ = self.est_.classes_
        return self

    def predict(self, X): return self.est_.predict(np.asarray(X, float))

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if hasattr(self.est_, "predict_proba"): return self.est_.predict_proba(X)
        d = self.est_.decision_function(X); p = 1 / (1 + np.exp(-d))
        return np.column_stack([1 - p, p])
