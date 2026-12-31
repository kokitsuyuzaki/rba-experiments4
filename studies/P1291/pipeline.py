"""P1291 (doi:10.3390/genes8100243): PCA-based unsupervised feature extraction, then LDA on one PC loading.

Orientation here is samples x probes; the paper's X is probes x samples, so its gene-space left singular
vectors u_k are the right singular vectors of this matrix, and its sample-side PC loadings v_k are the left ones.
A sample's loading therefore is its own probe profile projected on u_k and divided by the singular value, which is
how a held-out sample is placed in a space built from the training samples only.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from rba4.steps import bh

def row_center(Z): return Z - Z.mean(1, keepdims=True)   # prcomp centres the sample columns of probes x samples

def basis(Z):
    _, d, Vt = np.linalg.svd(row_center(np.asarray(Z, float)), full_matrices=False)
    return d, Vt

def pick(load, y, cand):
    """Component whose sample loadings separate the groups most clearly (two-sided Welch t-test)."""
    p = [stats.ttest_ind(load[y == np.unique(y)[0], k], load[y == np.unique(y)[1], k], equal_var=False).pvalue for k in cand]
    return cand[int(np.nanargmin(p))], np.asarray(p, float)

class SelectProbes(BaseEstimator, TransformerMixin):
    """Probes whose loading on one gene-space component is extreme: (u_ki/sd)^2 against chi-square(1), BH < alpha."""
    def __init__(self, component=1, alpha=0.01, choose=False, n_candidates=5):
        self.component, self.alpha, self.choose, self.n_candidates = component, alpha, choose, n_candidates
    def fit(self, X, y=None):
        Z = np.asarray(X, float); d, Vt = basis(Z); k = self.component
        if self.choose:
            cand = list(range(min(self.n_candidates, len(d))))
            k, self.pc_p_ = pick(row_center(Z) @ Vt.T / d, np.asarray(y), cand)
        u = Vt[k]; self.q_ = bh(stats.chi2.sf((u / u.std(ddof=1)) ** 2, 1))
        self.component_ = k; self.mask_ = self.q_ < self.alpha
        if self.mask_.sum() < 2: self.mask_ = np.zeros(len(u), bool); self.mask_[np.argsort(self.q_)[:2]] = True
        return self
    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]

class PCLoading(BaseEstimator, TransformerMixin):
    """One sample-side PC loading, recomputed on the selected probes."""
    def __init__(self, component=1, choose=False, n_candidates=5):
        self.component, self.choose, self.n_candidates = component, choose, n_candidates
    def fit(self, X, y=None):
        Z = np.asarray(X, float); self.d_, self.Vt_ = basis(Z); k = self.component
        if self.choose:
            cand = list(range(min(self.n_candidates, len(self.d_))))
            k, self.pc_p_ = pick(row_center(Z) @ self.Vt_.T / self.d_, np.asarray(y), cand)
        self.component_ = k; return self
    def transform(self, X):
        k = self.component_; return (row_center(np.asarray(X, float)) @ self.Vt_[k] / self.d_[k])[:, None]

class LDA(BaseEstimator, ClassifierMixin):
    """MASS::lda: group means, pooled within-group covariance, prior from the fitted rows or fixed."""
    def __init__(self, prior=None): self.prior = prior
    def fit(self, X, y):
        X = np.asarray(X, float); self.classes_ = np.unique(y); n = len(y)
        self.m_ = np.array([X[y == c].mean(0) for c in self.classes_])
        R = np.vstack([X[y == c] - m for c, m in zip(self.classes_, self.m_)])
        self.S_ = np.atleast_2d(R.T @ R / (n - len(self.classes_)))
        self.p_ = np.asarray(self.prior, float) if self.prior is not None else np.array([(y == c).mean() for c in self.classes_])
        return self
    def _log(self, X):
        Si = np.linalg.pinv(self.S_); X = np.asarray(X, float)
        return np.array([-0.5 * np.einsum("ij,jk,ik->i", X - m, Si, X - m) + np.log(p) for m, p in zip(self.m_, self.p_)]).T
    def predict_proba(self, X):
        L = self._log(X); L = L - L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)
    def predict(self, X): return self.classes_[self._log(X).argmax(1)]
