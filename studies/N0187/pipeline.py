"""N0187 (doi:10.3390/cimb48101039): the two fitted steps of the lesional-versus-non-lesional bulk classifier.

The paper's order, Section 2.6:

  de     "Genes from the AD-associated gene set that differed significantly between lesional and non-lesional
          samples were used as candidate features."                                                      (L1)
  lasso  "LASSO logistic regression with cross-validated selection of the penalty parameter was used to
          select a reduced feature set."                                                                 (L1)

and only then "Samples were then randomly divided into a training set (70%; n = 33) and a held-out test set
(30%; n = 14 ...)". The authors state the consequence themselves in Section 3.7 and in the Limitations.

Neither step's threshold is fully specified. The screen is implemented as a two-group moderated t test
(`rba4.steps.limma_p`, the paper names no test) at P < 0.05 on log2(CPM + 1); the penalty is chosen by the
10-fold cross-validated binomial deviance of an L1-penalised logistic regression, which is what glmnet's
`cv.glmnet` with `family = "binomial"` does. Both are recorded as assumptions in meta.yaml.

`LassoSelect` is a *transformer*, not the classifier: the paper selects features with LASSO and then trains
eight separate classifiers on them, of which logistic regression is the one it reports as best. Keeping the
selection as its own stage is what lets condition C_lasso and K_lasso be measured.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

CS = np.logspace(-3, 2, 60)          # the penalty grid searched by cross-validation


class DEScreen(BaseEstimator, TransformerMixin):
    """Two-group screen on the AD-associated gene set: keep the genes with P < alpha."""

    def __init__(self, alpha=0.05, adjust=False, min_k=2, func=None):
        self.alpha, self.adjust, self.min_k, self.func = alpha, adjust, min_k, func

    def fit(self, X, y):
        from rba4.steps import bh, limma_p
        f = self.func or limma_p
        X = np.asarray(X, float)
        p = f(X, np.asarray(y))
        v = bh(p) if self.adjust else p
        m = v < self.alpha
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(len(p), bool)
            m[np.argsort(p, kind="stable")[: self.min_k]] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class LassoSelect(BaseEstimator, TransformerMixin):
    """L1 logistic regression with the penalty chosen by k-fold CV; keeps the non-zero features.

    Standardisation uses only the rows this step is fitted on, so a corrected condition really does keep the
    held-out rows out of every quantity the step uses.
    """

    def __init__(self, cv=10, Cs=CS, min_k=2, random_state=0):
        self.cv, self.Cs, self.min_k, self.random_state = cv, Cs, min_k, random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        self.mu_ = X.mean(0)
        self.sd_ = np.where(X.std(0) > 0, X.std(0), 1.0)
        Z = (X - self.mu_) / self.sd_
        k = int(min(self.cv, np.bincount(y).min()))
        m = LogisticRegressionCV(Cs=list(self.Cs), cv=max(2, k), penalty="l1", solver="liblinear",
                                 scoring="neg_log_loss", random_state=self.random_state,
                                 max_iter=5000).fit(Z, y)
        self.C_ = float(np.ravel(m.C_)[0])
        coef = np.ravel(m.coef_)
        mask = np.abs(coef) > 1e-8
        self.fallback_ = mask.sum() < self.min_k
        if self.fallback_:
            mask = np.zeros(X.shape[1], bool)
            mask[np.argsort(-np.abs(coef))[: min(self.min_k, X.shape[1])]] = True
        self.coef_, self.mask_ = coef, mask
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return ((np.asarray(X, float) - self.mu_) / self.sd_)[:, self.mask_]


class FixedKeep(BaseEstimator, TransformerMixin):
    """A column filter fixed in advance: used to pin the candidate set to the authors' own 29 genes.

    It learns nothing, so it carries no `leak` label; it exists so that the fidelity arm can isolate the
    LASSO step while leaving the screen out of the comparison altogether.
    """

    def __init__(self, mask=None):
        self.mask = mask

    def fit(self, X, y=None):
        self.mask_ = np.asarray(self.mask, bool)
        assert len(self.mask_) == np.asarray(X).shape[1], (len(self.mask_), np.asarray(X).shape)
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


def logistic():
    """caret method = 'glm' with family binomial: an unpenalised logistic regression, no tuned parameter.

    scikit-learn penalises by default, so the penalty is switched off explicitly; with 33 training rows and
    a handful of selected genes the unpenalised fit is what the paper ran.
    """
    return LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
