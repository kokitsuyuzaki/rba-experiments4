"""P1287 (doi:10.3390/ijms17050696): PCA-based unsupervised feature extraction, then LDA on L PC loadings.

The paper's matrix X is probes x samples with each *column* (sample) standardised over the probes
(Section 3.2). Its gene-space PC scores u_k are the eigenvectors of the gram matrix G = X X^T, and the
sample-side PC loadings are v_k = X^T u_k. Here the matrix is stored samples x probes, so the paper's
u_k are the right singular vectors of this matrix and its v_k are proportional to the left ones. No
centring is applied: the text defines the decomposition on X itself, and each sample already has mean
zero over the probes, so prcomp-style centring of the sample columns would be a no-op anyway.

A held-out sample is placed in a space built from the training samples by projecting its own probe
profile on the training u_k; dividing by the singular value only rescales each coordinate, which leaves
a linear discriminant with a pooled within-class covariance unchanged.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin

from rba4.steps import bh


def basis(Z):
    """Right singular vectors (the paper's gene-space PC scores) and singular values of samples x probes."""
    _, d, Vt = np.linalg.svd(np.asarray(Z, float), full_matrices=False)
    return d, Vt


def loadings(Z, d, Vt):
    """Sample-side PC loadings v_k = X^T u_k, rescaled by the singular value."""
    return np.asarray(Z, float) @ Vt.T / np.where(d > 0, d, 1)


class SelectOutliers(BaseEstimator, TransformerMixin):
    """Section 3.2: pick the PCs whose sample loadings separate the groups (t test, p < p_cut), then call a
    probe an outlier when the sum over those PCs of (u_ki / sigma_k)^2 is large against chi-square(|Omega|),
    Benjamini-Hochberg adjusted p < alpha."""

    def __init__(self, alpha=0.01, p_cut=0.05, n_candidates=None, min_k=2):
        self.alpha, self.p_cut, self.n_candidates, self.min_k = alpha, p_cut, n_candidates, min_k

    def fit(self, X, y=None):
        Z = np.asarray(X, float)
        y = np.asarray(y)
        d, Vt = basis(Z)
        L = loadings(Z, d, Vt)
        cand = range(len(d) if self.n_candidates is None else min(self.n_candidates, len(d)))
        a, b = np.unique(y)
        self.pc_p_ = np.array([stats.ttest_ind(L[y == a, k], L[y == b, k]).pvalue for k in cand])
        omega = np.flatnonzero(np.nan_to_num(self.pc_p_, nan=1.0) < self.p_cut)
        if len(omega) == 0:                      # no separating PC in this fold: fall back to the best one
            omega = np.array([int(np.nanargmin(self.pc_p_))])
        u = Vt[omega]
        self.omega_ = omega
        stat = ((u / u.std(axis=1, ddof=1)[:, None]) ** 2).sum(0)
        self.p_ = stats.chi2.sf(stat, len(omega))
        self.q_ = bh(self.p_)
        self.mask_ = self.q_ < self.alpha
        if self.mask_.sum() < self.min_k:
            self.mask_ = np.zeros(Z.shape[1], bool)
            self.mask_[np.argsort(self.p_, kind="stable")[: self.min_k]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class PCLoadings(BaseEstimator, TransformerMixin):
    """Section 3.5: "the PC loadings were recomputed using only the ... selected" probes; the first L of them."""

    def __init__(self, n_components=4):
        self.n_components = n_components

    def fit(self, X, y=None):
        self.d_, self.Vt_ = basis(X)
        self.k_ = min(self.n_components, len(self.d_))
        return self

    def transform(self, X):
        return loadings(X, self.d_, self.Vt_)[:, : self.k_]


class LDA(BaseEstimator, ClassifierMixin):
    """MASS::lda as used in Section 3.5 with prior = rep(1/2, 2): group means, pooled within-group
    covariance, fixed or empirical prior. Same reimplementation as studies/P1291/pipeline.py."""

    def __init__(self, prior=None):
        self.prior = prior

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        n = len(y)
        self.m_ = np.array([X[y == c].mean(0) for c in self.classes_])
        R = np.vstack([X[y == c] - m for c, m in zip(self.classes_, self.m_)])
        self.S_ = np.atleast_2d(R.T @ R / (n - len(self.classes_)))
        self.p_ = (np.asarray(self.prior, float) if self.prior is not None
                   else np.array([(y == c).mean() for c in self.classes_]))
        return self

    def _log(self, X):
        Si = np.linalg.pinv(self.S_)
        X = np.asarray(X, float)
        return np.array([-0.5 * np.einsum("ij,jk,ik->i", X - m, Si, X - m) + np.log(p)
                         for m, p in zip(self.m_, self.p_)]).T

    def predict_proba(self, X):
        L = self._log(X)
        L = L - L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._log(X).argmax(1)]


def accuracy_scorer(y, score):
    """The criterion the paper's trial-and-error over L maximises; score is P(tumour)."""
    pos = np.unique(y)[1]
    return float((((np.asarray(score, float) > 0.5).astype(int)) == (np.asarray(y) == pos)).mean())
