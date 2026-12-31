"""N0266 - the paper's fitted steps, each one re-fittable inside an outer training fold.

The authors' order of operations (sections 2.2-2.7) is, on the merged 76-sample set which is
also the set they report accuracy on:

    ComBat/sva batch removal over GSE151631 + GSE77938   -> stage `combat`   L2
    KC vs Ctrl differential expression, FDR<0.05 |lfc|>1  -> stage `deg`      L1
    [ssGSEA immune correlation -> WGCNA -> DAVID KEGG]    -> fixed pool, NOT audited
    LASSO + RFE + RF screening, overlap taken             -> stage `screen`   L1
    e1071 svm(scale = TRUE) column standardisation        -> stage `scale`    L2
    subset size = the one with the highest CV accuracy    -> `tuning`         L6

The bracketed narrowing is collapsed into a fixed, label-free restriction to the genes of the
eleven KEGG pathways the paper's own Table 3 reports for its cross-talk network.  WGCNA, GSVA
and DAVID are not installed and DAVID is not scriptable; the restriction is identical in every
condition and is recorded as METHOD_UNDERSPECIFIED in meta.yaml rather than presented as a
reproduction of those three steps.

Column layout of X: [batch, (label if labelled design), features...], because rba4.steps.ComBat
reads the batch code from column 0 and n_cov design columns after it.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import lars_path
from sklearn.svm import SVC

from rba4.steps import bh, limma_p

__all__ = ["DegPool", "Screen", "kegg_pool_mask", "svm_estimator"]


class DegPool(BaseEstimator, TransformerMixin):
    """The paper's differential-expression filter, intersected with the fixed pathway pool.

    limma's moderated t on the fitting rows, Benjamini-Hochberg over every input column (the
    paper's universe), then FDR < alpha and |log2 fold change| > lfc, then the pathway pool.
    `pool` is a boolean mask over the input columns and is a constant of the analysis.
    """

    def __init__(self, pool=None, alpha=0.05, lfc=1.0, min_k=10):
        self.pool, self.alpha, self.lfc, self.min_k = pool, alpha, lfc, min_k

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        p = limma_p(X, y)
        q = bh(p)
        a, b = X[y == np.unique(y)[0]], X[y == np.unique(y)[1]]
        lfc = np.abs(b.mean(0) - a.mean(0))
        m = (q < self.alpha) & (lfc > self.lfc)
        self.n_deg_ = int(m.sum())                       # DEGs before the pathway restriction
        if self.pool is not None:
            m = m & np.asarray(self.pool, bool)
        self.fallback_ = bool(m.sum() < self.min_k)
        if self.fallback_:                               # keep the task defined in a thin fold
            cand = np.flatnonzero(self.pool) if self.pool is not None else np.arange(X.shape[1])
            o = cand[np.argsort(p[cand], kind="stable")][: self.min_k]
            m = np.zeros(X.shape[1], bool)
            m[o] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class Screen(BaseEstimator, TransformerMixin):
    """LASSO + RFE + RF run on the fitting rows, the overlap of the three kept (section 2.6).

    Each algorithm keeps `k` genes; the stage keeps their intersection, which is what the paper
    does ("we compare the results of the three algorithms and select the overlapping part as the
    final combination").  With k = 19 the paper's three sets were 15, 19 and 18 genes and their
    overlap was 8.  A single k for all three is a recorded simplification: the paper does not say
    how the LASSO and RF counts were fixed.
    """

    def __init__(self, k=19, random_state=0, min_k=2):
        self.k, self.random_state, self.min_k = k, random_state, min_k

    def _lasso(self, X, y, k):
        """LARS, the `lars` package's own algorithm: the first k variables to enter the path."""
        _, _, coefs = lars_path(X - X.mean(0), y - y.mean(), method="lar", max_iter=max(k, 1) + 5)
        order = []
        seen = set()
        for step in range(coefs.shape[1]):
            for j in np.flatnonzero(coefs[:, step]):
                if j not in seen:
                    seen.add(int(j))
                    order.append(int(j))
            if len(order) >= k:
                break
        return np.asarray(order[:k], int)

    def _rfe(self, X, y, k):
        r = RFE(SVC(kernel="linear", C=1.0), n_features_to_select=min(k, X.shape[1]), step=0.1)
        r.fit(X, y)
        return np.flatnonzero(r.support_)

    def _rf(self, X, y, k):
        f = RandomForestClassifier(500, random_state=self.random_state, n_jobs=1).fit(X, y)
        return np.argsort(-f.feature_importances_, kind="stable")[: min(k, X.shape[1])]

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y).astype(float)
        k = min(int(self.k), X.shape[1])
        sets = [self._lasso(X, y, k), self._rfe(X, y, k), self._rf(X, y, k)]
        self.n_each_ = [int(len(s)) for s in sets]
        keep = set(sets[0]) & set(sets[1]) & set(sets[2])
        self.n_overlap_ = len(keep)
        self.fallback_ = len(keep) < self.min_k
        if self.fallback_:
            # votes across the three algorithms, ties broken by random-forest importance
            votes = np.zeros(X.shape[1], int)
            for s in sets:
                votes[s] += 1
            imp = RandomForestClassifier(
                200, random_state=self.random_state, n_jobs=1).fit(X, y).feature_importances_
            order = np.lexsort((-imp, -votes))
            keep = set(order[: self.min_k].tolist())
        m = np.zeros(X.shape[1], bool)
        m[sorted(keep)] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


def kegg_pool_mask(genes, pool_file) -> np.ndarray:
    """Boolean mask over `genes` for the eleven Table 3 KEGG cross-talk pathways."""
    pool = {l.strip() for l in open(pool_file) if l.strip()}
    return np.asarray([g in pool for g in genes], bool)


def svm_estimator():
    """e1071::svm defaults as the paper names them: sigmoid kernel, cost 1, gamma 1/p, coef0 0.

    e1071 standardises the columns itself (`scale = TRUE`); here that is the separate `scale`
    stage, so the estimator does no scaling of its own.
    """
    return SVC(kernel="sigmoid", C=1.0, gamma="auto", coef0=0.0)
