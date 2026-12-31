"""N0229: the two fitted steps of the released pancancer_classifier.py, as transformers.

Both act on the expression block alone.  The released script appends the 33 cancer-type dummies and
the log10 mutation-burden column *after* the scaler, so those columns are never standardised; the
column layout here is [expression | covariates] and n_expr / n_cov mark the boundary.

MadKeep is `med_dev = mad(x_df); x_df = x_df[med_dev.sort_values(ascending=False).index[:num_features]]`
ScaleExpr is `fitted_scaler = StandardScaler().fit(x_df); x_df = fitted_scaler.transform(x_df)`
Both run before `train_test_split` in the authors' script.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import SGDClassifier
from statsmodels.robust.scale import mad

NKEEP, ALPHA, L1 = 8000, 0.1, 0.15      # the grid winner in classifiers/RAS/classifier_summary.txt


class MadKeep(BaseEstimator, TransformerMixin):
    """The first n_expr columns are expression; keep the n with the largest MAD over the fitting rows."""
    def __init__(self, n=8000, n_expr=0):
        self.n, self.n_expr = n, n_expr

    def fit(self, X, y=None):
        d = mad(np.asarray(X[:, :self.n_expr], np.float64))
        m = np.zeros(self.n_expr, bool); m[np.argsort(-d, kind="stable")[:self.n]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X)
        return np.hstack([X[:, :self.n_expr][:, self.mask_], X[:, self.n_expr:]])


class ScaleExpr(BaseEstimator, TransformerMixin):
    """StandardScaler on the expression block only; covariates are passed through, as in the repo."""
    def __init__(self, n_cov=0):
        self.n_cov = n_cov

    def fit(self, X, y=None):
        Z = np.asarray(X, np.float64)[:, :X.shape[1] - self.n_cov]
        self.mu_ = Z.mean(0); s = Z.std(0); self.sd_ = np.where(s > 0, s, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, np.float64); k = X.shape[1] - self.n_cov
        return np.hstack([(X[:, :k] - self.mu_) / self.sd_, X[:, k:]])


def sgd(alpha=ALPHA, l1=L1):
    """pancancer_classifier.py's estimator: SGDClassifier(loss='log', penalty='elasticnet',
    max_iter=5, tol=None, class_weight='balanced', random_state=0)."""
    return SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=alpha, l1_ratio=l1,
                         class_weight="balanced", max_iter=5, tol=None, random_state=0)
