"""N0252: the fitted steps of the paper's machine-learning pipeline.

CorrSelect and ENet are helper.featureSelection(mode="corr") and helper.trainElasticNet of
github.com/e-stan/covid_19_analysis.  ComBatCtx is rba4.steps.ComBat with the two additions a
by-batch split needs: a block of never-evaluated context rows that is always part of the fit, and a
rule for a batch that is absent from the fitting rows.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.linear_model import ElasticNet
from rba4.steps import ComBat


class CorrSelect(BaseEstimator, TransformerMixin):
    """helper.featureSelection(mode='corr'): the top fraction of metabolites by |Pearson r| with y."""
    def __init__(self, frac=0.33):
        self.frac = frac

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        k = int(self.frac * X.shape[1])
        r = np.abs([stats.pearsonr(X[:, j], y)[0] if X[:, j].std() > 0 else 0.0 for j in range(X.shape[1])])
        r = np.nan_to_num(r)
        m = np.zeros(X.shape[1], bool); m[np.argsort(-r, kind="stable")[:k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class ENet(BaseEstimator, ClassifierMixin):
    """helper.trainElasticNet: sklearn ElasticNet on 0/1 labels; the regression output is the score."""
    def __init__(self, alpha=10.0, l1_ratio=0.0):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m_ = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, fit_intercept=True,
                             max_iter=10000).fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def decision_function(self, X):
        return self.m_.predict(np.asarray(X, float))

    def predict(self, X):
        return (self.decision_function(X) > 0.5).astype(int)


class ComBatCtx(ComBat):
    """ComBat over [batch | features] with two additions.

    context  rows that are never evaluated and are always part of the fit (the authors corrected
             every sample of the run together, not only the modelled ones).
    A batch absent from the fitting rows keeps gamma = 0 and delta = 1, i.e. it passes through
    unchanged, instead of raising.  With a by-batch split that is the whole question.
    """
    def __init__(self, context=None, n_cov=0, tol=1e-4):
        super().__init__(n_cov=n_cov, tol=tol)
        self.context = context

    def fit(self, X, y=None):
        Z = np.asarray(X, float)
        if self.context is not None and len(self.context):
            Z = np.vstack([Z, np.asarray(self.context, float)])
        return super().fit(Z, None)

    def transform(self, X):
        X = np.asarray(X, float)
        b, C, Dm = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]
        i = np.searchsorted(self.batches_, b)
        seen = (i < len(self.batches_)) & (self.batches_[np.minimum(i, len(self.batches_) - 1)] == b)
        g = np.zeros_like(Dm); d = np.ones_like(Dm)
        g[seen] = np.array(self.g_)[i[seen]]; d[seen] = np.array(self.d_)[i[seen]]
        base = self.alpha_ + C @ self.beta_
        self.unseen_ = int((~seen).sum())
        return ((Dm - base) / self.sd_ - g) / np.sqrt(d) * self.sd_ + base
