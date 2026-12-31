"""Fitted steps of N0110, each with an out-of-sample extension.

Order of operations in the paper:
  1. raw counts -> TPM -> log2(x+1): per sample, not a leak.
  2. DESeq2 DGEA on the counts with the dataset as a covariate, fitted on the four training
     folds of each split -- the paper does confine this step, so it is correct as published;
     it is varied here only to say what the step would have been worth had it not been.
     Its one exception is not: the non-tumour male-versus-female contrast was fitted on all
     of GTEx "outside of the cross-validation scheme" and strikes genes off the panel  -> L1
  3. each dataset z-scored over *all* of its own samples before concatenation, the external
     cohorts included -- the paper says in print that the training set's mean and standard
     deviation could not be applied to the test data                                  -> L2
  4. four selectors x 5 folds, combined by robust rank aggregation into a top-300 panel;
     also confined to the training folds as published                                  -> L1
  5. the panel size and the evaluation model are chosen by comparing performance on the
     same two external datasets whose AUROC is reported                                 -> L6

The stage order below follows the paper: the differential-expression filter runs on the log2
TPM values before standardisation, which is what makes its |log2 fold change| > 1 threshold
mean what it means there; z-scoring would compress every gene to unit variance first.

Column 0 of every matrix carries the dataset code; `ZScore` consumes nothing and passes it on,
`Dgea` and `Panel` ignore it, and the estimator never sees it (it is dropped by `Drop`).
DESeq2 is replaced by limma's moderated t on the log2 TPM values, recorded as an assumption.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rba4.steps import bh, limma_p

__all__ = ["ZScore", "Dgea", "Panel", "Drop", "rra"]


class ZScore(BaseEstimator, TransformerMixin):
    """Per-dataset, per-gene standardisation; the statistics come from the fitting rows only.

    Column 0 holds the dataset code.  Under the paper's order this step is fitted on every
    sample of every dataset, which is what makes a held-out sample contribute to the mean and
    standard deviation that are applied to it.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.stats_ = {}
        for b in np.unique(X[:, 0]):
            V = X[X[:, 0] == b, 1:]
            s = V.std(0)
            self.stats_[b] = (V.mean(0), np.where(s > 0, s, 1.0))
        self.fallback_ = (np.zeros(X.shape[1] - 1), np.ones(X.shape[1] - 1))
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        out = np.empty_like(X[:, 1:])
        for b in np.unique(X[:, 0]):
            m = X[:, 0] == b
            mu, sd = self.stats_.get(b, self.fallback_)
            out[m] = (X[m, 1:] - mu) / sd
        return np.column_stack([X[:, 0], out])


class Dgea(BaseEstimator, TransformerMixin):
    """Differential expression filter: tumour versus non-tumour, minus the sex-related genes.

    `exclude` is a fixed boolean mask of genes struck off before the filter: the paper removes
    genes that separate non-tumour males from non-tumour females, a contrast it computes on all
    of GTEx "outside of the cross-validation scheme".  That contrast needs the 29 female GTEx
    samples, which are not rows of the male-only cohort evaluated here, so the mask cannot be
    refitted inside a fold of this task; it is computed once and held identical in every
    condition.  The GTEx male non-tumour labels do enter it, so the Delta measured here is a
    lower bound on the paper's supervised-selection path.  This is recorded in notes.md.
    """

    def __init__(self, exclude=None, alpha=0.05, min_diff=1.0, top=None, min_k=50):
        self.exclude, self.alpha, self.min_diff, self.top, self.min_k = (
            exclude, alpha, min_diff, top, min_k)

    def fit(self, X, y):
        X = np.asarray(X, float)
        V = X[:, 1:]
        y = np.asarray(y)
        # the paper adds the originating dataset to the DESeq2 design "such that expression
        # differences due to the condition of interest were not masked"; centring each dataset's
        # genes on its own fitting-row means is the same adjustment for a two-group moderated t
        C = V.copy()
        for b in np.unique(X[:, 0]):
            k = X[:, 0] == b
            C[k] = V[k] - V[k].mean(0)
        p = limma_p(C, y)
        q = bh(p)
        c = np.unique(y)
        lfc = V[y == c[1]].mean(0) - V[y == c[0]].mean(0)
        m = (q < self.alpha) & (np.abs(lfc) > self.min_diff)
        if self.exclude is not None:
            m &= ~np.asarray(self.exclude, bool)
        self.n_deg_ = int(m.sum())
        allowed = (np.ones(V.shape[1], bool) if self.exclude is None
                   else ~np.asarray(self.exclude, bool))
        if m.sum() < self.min_k:
            # a fold with too few significant genes still needs features; the most significant
            # genes that the fixed exclusion mask allows are used instead
            o = np.argsort(np.where(allowed, p, np.inf), kind="stable")
            m = np.zeros(V.shape[1], bool)
            m[o[: self.min_k]] = True
        if self.top is not None and m.sum() > self.top:
            o = np.argsort(np.where(m, p, np.inf), kind="stable")
            m = np.zeros(V.shape[1], bool)
            m[o[: self.top]] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X, float)
        return np.column_stack([X[:, 0], X[:, 1:][:, self.mask_]])


def rra(ranklists, n):
    """Robust rank aggregation (Kolde 2012): the smallest order-statistic beta p-value.

    Each list gives every gene a normalised rank in (0, 1]; for a gene those are sorted and the
    k-th smallest is compared with the Beta(k, m - k + 1) distribution it would follow were the
    lists random.  The gene's score is the smallest of those m probabilities, so a gene ranked
    highly by even one or two lists scores well.
    """
    R = np.sort(np.array([(np.asarray(r) + 1) / n for r in ranklists], float), axis=0)
    m = R.shape[0]
    k = np.arange(1, m + 1)[:, None]
    return stats.beta.cdf(R, k, m - k + 1).min(0)


class Panel(BaseEstimator, TransformerMixin):
    """The paper's four selectors combined by robust rank aggregation; keeps the top `k`.

    The four are the DGEA p-value, a random-forest importance ranking, SVM-RFE with a linear
    kernel and an L1 logistic regression, each over the genes the DGEA filter left.  The random
    forest is one 500-tree fit rather than the paper's 1,000 reseeded fits and SVM-RFE removes
    a quarter of the remaining features per step rather than 0.1 %; both budgets are identical
    in every condition, which is what the comparison needs, and both are smaller than the
    paper's, which is reproduced only in A0.
    """

    def __init__(self, k=50, random_state=0, rfe_target=300):
        self.k, self.random_state, self.rfe_target = k, random_state, rfe_target

    def fit(self, X, y):
        V = np.asarray(X, float)[:, 1:]
        y = np.asarray(y)
        p = V.shape[1]
        Z = StandardScaler().fit_transform(V)
        lists = []
        pv = limma_p(V, y)
        lists.append(stats.rankdata(pv, method="ordinal") - 1)
        rf = RandomForestClassifier(500, random_state=self.random_state, n_jobs=1,
                                    class_weight="balanced").fit(V, y)
        lists.append(stats.rankdata(-rf.feature_importances_, method="ordinal") - 1)
        tgt = min(self.rfe_target, p)
        r = RFE(LinearSVC(C=1.0, max_iter=3000, dual="auto", class_weight="balanced"),
                n_features_to_select=tgt, step=0.25).fit(Z, y)
        lists.append(stats.rankdata(r.ranking_, method="ordinal") - 1)
        lg = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=3000,
                                class_weight="balanced").fit(Z, y)
        lists.append(stats.rankdata(-np.abs(lg.coef_[0]), method="ordinal") - 1)
        self.scores_ = rra(lists, p)
        self.mask_ = np.zeros(p, bool)
        self.mask_[np.argsort(self.scores_, kind="stable")[: min(self.k, p)]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X, float)
        return np.column_stack([X[:, 0], X[:, 1:][:, self.mask_]])


class Drop(BaseEstimator, TransformerMixin):
    """Drop the dataset-code column just before the estimator; learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, 1:]
