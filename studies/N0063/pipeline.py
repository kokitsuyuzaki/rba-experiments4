"""Fitted steps of N0063, each with an out-of-sample extension.

Order of operations in the paper (Materials and methods, "Data download" and the two sections
that follow):
  1. limma normalisation of the merged probe-level data across all 283 arrays       -> L2
  2. `combat` from sva across GSE27011, GSE40888 and GSE40732                        -> L2
  3. limma differential expression on the combined dataset (|logFC| > 0,
     BH adj.P < 0.05) intersected with the 179 iron-metabolism genes -> 15 IMRDEGs   -> L1
  4. SVM-RFE over the IMRDEGs; the gene count is read off the accuracy curve of the
     same 10-fold cross-validation that is reported as the model's performance       -> L4/L6
  5. LASSO binomial logistic regression risk score, lambda.min by 10-fold CV.

Column 0 of the matrix carries the series code for ComBat (rba4.steps.ComBat's convention);
`Quantile` passes it through untouched and `ComBatBatch` consumes it.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rba4.steps import ComBat, bh, limma_p

__all__ = ["Quantile", "ComBatBatch", "DegImrg", "SvmRfe", "LassoRisk"]


class Quantile(BaseEstimator, TransformerMixin):
    """limma `normalizeBetweenArrays(method="quantile")` with a held-out extension.

    The reference distribution is the mean of the sorted expression vectors of the fitting
    arrays.  A new array is mapped onto it through its own within-array ranks, so a held-out
    array needs nothing from any other held-out array.  Column 0 (the series code) is passed
    through unchanged.

    `ranks` may hold the within-array average ranks of every row of the matrix, precomputed
    once.  A rank is a within-array quantity that uses no other sample, so precomputing it
    changes nothing about which samples the step is fitted on; it only avoids re-ranking
    5 million values on every fold.  `keep` restricts the output to a fixed set of genes:
    ComBat and everything after it are gene-wise, so the columns that are dropped here cannot
    affect the columns that are kept, while the ranks that define the mapping still come from
    the whole array.
    """

    def __init__(self, ranks=None, keep=None):
        self.ranks, self.keep = ranks, keep

    def fit(self, X, y=None):
        V = np.asarray(X, dtype=np.float32)[:, 1:]
        self.ref_ = np.sort(V, axis=1).mean(0, dtype=np.float64)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        V = X[:, 1:]
        p = V.shape[1]
        if self.ranks is not None:
            assert np.shape(self.ranks) == V.shape, "precomputed ranks do not match the matrix"
            r = np.asarray(self.ranks, float)
        else:
            r = rankdata(V, method="average", axis=1) - 1.0
        if self.keep is not None:
            r = r[:, np.asarray(self.keep, bool)]
        grid = np.arange(len(self.ref_), dtype=float)
        out = np.interp(r * (len(self.ref_) - 1) / max(1, p - 1), grid, self.ref_)
        return np.column_stack([X[:, 0], out])


class ComBatBatch(BaseEstimator, TransformerMixin):
    """Parametric ComBat with the series as the only design column (`mod = NULL`).

    The paper names only `combat(...)` from sva and gives no design matrix, so the outcome is
    not recorded as entering the design; the label-bearing variant is reported separately in
    `run.py` as a bound on what a `mod = model.matrix(~group)` call would have done.
    """

    def __init__(self, with_label=False):
        self.with_label = with_label

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        if self.with_label:
            self.base_ = float(np.mean(np.asarray(y, float)))
            X = np.column_stack([X[:, :1], np.asarray(y, float), X[:, 1:]])
        self.cb_ = ComBat(n_cov=1 if self.with_label else 0).fit(X)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        if self.with_label:
            # a held-out sample cannot supply its own label: the design column takes the
            # fitting rows' mean, the only label-free value available at prediction time
            X = np.column_stack([X[:, :1], np.full(len(X), self.base_), X[:, 1:]])
        return self.cb_.transform(X)


class DegImrg(BaseEstimator, TransformerMixin):
    """limma moderated t inside a fixed gene list.

    `k` keeps the k most significant genes of the list, `alpha` keeps those at BH q < alpha.
    The paper's own rule is `alpha=0.05` with `|logFC| > 0`, which on this reconstruction
    retains 26 genes of 17,730 against the paper's 1,546 and 4 iron-metabolism genes against
    its 15, so the primary conditions use the rank rule at the paper's own reported count
    (k = 15).  Both counts are reported in `results.json`; this substitution is the study's
    one assumption and makes the fidelity F3.
    """

    def __init__(self, keep=None, alpha=None, k=15, min_k=4):
        self.keep, self.alpha, self.k, self.min_k = keep, alpha, k, min_k

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        p = limma_p(X, y)
        q = bh(p)
        c = np.unique(y)
        lfc = X[y == c[1]].mean(0) - X[y == c[0]].mean(0)
        base = np.ones(X.shape[1], bool) if self.keep is None else np.asarray(self.keep, bool)
        deg = (q < 0.05) & (np.abs(lfc) > 0)
        self.n_deg_ = int(deg.sum())
        self.n_up_ = int((deg & (lfc > 0)).sum())
        self.n_down_ = int((deg & (lfc < 0)).sum())
        self.n_deg_in_list_ = int((deg & base).sum())
        m = (deg & base) if self.alpha is not None else np.zeros(X.shape[1], bool)
        if self.k is not None:
            o = np.argsort(np.where(base, p, np.inf), kind="stable")
            m = np.zeros(X.shape[1], bool)
            m[o[: self.k]] = True
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            o = np.argsort(np.where(base, p, np.inf), kind="stable")
            m = np.zeros(X.shape[1], bool)
            m[o[: self.min_k]] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class SvmRfe(BaseEstimator, TransformerMixin):
    """Linear SVM recursive feature elimination; keeps the k highest-ranked features."""

    def __init__(self, k=4, random_state=0):
        self.k, self.random_state = k, random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        p = X.shape[1]
        k = int(min(max(1, self.k), p))
        Z = StandardScaler().fit_transform(X)
        r = RFE(LinearSVC(C=1.0, max_iter=5000, dual="auto"), n_features_to_select=k,
                step=1).fit(Z, np.asarray(y))
        self.mask_ = r.support_
        self.ranking_ = r.ranking_
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class LassoRisk(BaseEstimator, ClassifierMixin):
    """glmnet `family="binomial", alpha=1`, lambda.min by k-fold CV on the training rows."""

    def __init__(self, cv=10, random_state=500):
        self.cv, self.random_state = cv, random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.sc_ = StandardScaler().fit(X)
        Z = self.sc_.transform(X)
        k = int(min(self.cv, np.bincount(y.astype(int)).min()))
        cv = StratifiedKFold(max(2, k), shuffle=True, random_state=self.random_state)
        best = (-np.inf, 1.0)
        for C in np.logspace(-3, 2, 12):
            sc = []
            for a, b in cv.split(Z, y):
                if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                    continue
                m = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                       max_iter=5000).fit(Z[a], y[a])
                sc.append(roc_auc_score(y[b], m.decision_function(Z[b])))
            v = np.mean(sc) if sc else -np.inf
            if v > best[0]:
                best = (v, C)
        self.C_ = float(best[1])
        self.m_ = LogisticRegression(penalty="l1", solver="liblinear", C=self.C_,
                                     max_iter=5000).fit(Z, y)
        return self

    def decision_function(self, X):
        return self.m_.decision_function(self.sc_.transform(np.asarray(X, float)))

    def predict_proba(self, X):
        return self.m_.predict_proba(self.sc_.transform(np.asarray(X, float)))

    def predict(self, X):
        return self.m_.predict(self.sc_.transform(np.asarray(X, float)))

