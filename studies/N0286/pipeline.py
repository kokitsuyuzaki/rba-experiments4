"""Fitted steps of N0286, each with an out-of-sample extension.

Order of operations in the paper (Materials and methods):
  1. ComBat over the merged 292-sample matrix, "under known batch labels"   -> L2
  2. limma "Treatment vs Control" on the batch-corrected matrix,
     |log2FC| > 1 and adj.P < 0.05, intersected with the GeneCards RSRG list -> L1
  3. LASSO, SVM-RFE and random forest on all samples, intersection = the
     six feature genes                                                        -> L1
  4. 7:3 split, ten algorithms trained with cross-validation, the one with
     the highest AUC *on the test set* reported                               -> L6

Step 1 carries the batch code in column 0 of the matrix (rba4.steps.ComBat's convention) and
drops it on transform.  Steps 2 and 3 are plain fitted selectors.  Step 4 is `Pipe.grid`, so
`run_conditions` turns it into the condition pair C_tuning / K_tuning.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from rba4.steps import ComBat, bh, limma_p

__all__ = ["ComBatBatch", "DegRsrg", "TripleSelect", "MultiAlgo", "ALGOS"]


class ComBatBatch(BaseEstimator, TransformerMixin):
    """Parametric ComBat with the series as the only design column (`mod = NULL`).

    Verified against the authors' own deposited output: fitting this on `merge.preNorm` and
    transforming reproduces `merge.normalize` to 7e-14, while the same correction with the
    tumour/normal label added to the design differs from it by up to 14.6 expression units.
    The paper's correction therefore saw the batches and not the outcome.
    """

    def fit(self, X, y=None):
        self.cb_ = ComBat(n_cov=0).fit(np.asarray(X, float))
        return self

    def transform(self, X):
        return self.cb_.transform(np.asarray(X, float))


class DegRsrg(BaseEstimator, TransformerMixin):
    """limma moderated t, BH q < alpha and |log2 FC| > min_diff, intersected with a fixed list."""

    def __init__(self, keep=None, alpha=0.05, min_diff=1.0, min_k=8):
        self.keep, self.alpha, self.min_diff, self.min_k = keep, alpha, min_diff, min_k

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        p = limma_p(X, y)
        q = bh(p)
        c = np.unique(y)
        lfc = X[y == c[1]].mean(0) - X[y == c[0]].mean(0)
        m = (q < self.alpha) & (np.abs(lfc) > self.min_diff)
        base = np.ones(X.shape[1], bool) if self.keep is None else np.asarray(self.keep, bool)
        m = m & base
        self.n_deg_ = int(((q < self.alpha) & (np.abs(lfc) > self.min_diff)).sum())
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            # keep the most significant genes of the fixed list so the fold still has features
            o = np.argsort(np.where(base, p, np.inf), kind="stable")
            m = np.zeros(X.shape[1], bool)
            m[o[: self.min_k]] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class TripleSelect(BaseEstimator, TransformerMixin):
    """Intersection of a LASSO path, SVM-RFE and a random-forest importance ranking.

    The paper's three selectors kept 18, 25 and 15 genes of the 45 DE-RSRGs and their
    intersection was the six reported feature genes.  Here: LASSO = non-zero coefficients at
    the cross-validated penalty; SVM-RFE = RFECV with a linear kernel, the feature count at
    the smallest cross-validation error; random forest = the `rf_top` highest Gini
    importances.  The three cross-validations run inside whatever rows this step is fitted on.
    """

    def __init__(self, rf_top=15, random_state=0, min_k=2, cv=5):
        self.rf_top, self.random_state, self.min_k, self.cv = rf_top, random_state, min_k, cv

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        p = X.shape[1]
        k = int(min(self.cv, np.bincount(y.astype(int)).min(), 5))
        cv = StratifiedKFold(max(2, k), shuffle=True, random_state=self.random_state)
        Z = StandardScaler().fit_transform(X)
        # LASSO path: the penalty with the best cross-validated AUC, then its non-zero genes
        best = (-np.inf, 1.0)
        for C in np.logspace(-3, 1, 20):
            sc = []
            for a, b in cv.split(Z, y):
                mdl = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                         max_iter=2000).fit(Z[a], y[a])
                if len(np.unique(y[b])) < 2:
                    continue
                sc.append(roc_auc_score(y[b], mdl.decision_function(Z[b])))
            v = np.mean(sc) if sc else -np.inf
            if v > best[0]:
                best = (v, C)
        las = LogisticRegression(penalty="l1", solver="liblinear", C=best[1],
                                 max_iter=2000).fit(Z, y)
        self.lasso_C_ = float(best[1])
        m_las = np.abs(las.coef_[0]) > 0
        rfe = RFECV(LinearSVC(C=1.0, max_iter=5000, dual="auto"), step=1,
                    min_features_to_select=1, cv=cv, scoring="accuracy").fit(Z, y)
        m_rfe = rfe.support_
        rf = RandomForestClassifier(500, random_state=self.random_state, n_jobs=1).fit(X, y)
        m_rf = np.zeros(p, bool)
        m_rf[np.argsort(-rf.feature_importances_, kind="stable")[: self.rf_top]] = True
        m = m_las & m_rfe & m_rf
        self.counts_ = (int(m_las.sum()), int(m_rfe.sum()), int(m_rf.sum()))
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            o = np.argsort(-rf.feature_importances_, kind="stable")
            m = np.zeros(p, bool)
            m[o[: self.min_k]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class PLSDA(BaseEstimator, ClassifierMixin):
    """caret's `pls` for a two-class outcome: PLS regression on the 0/1 indicator."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n = min(self.n_components, np.asarray(X).shape[1])
        self.m_ = PLSRegression(n_components=max(1, n), scale=True)
        self.m_.fit(np.asarray(X, float), (np.asarray(y) == self.classes_[1]).astype(float))
        return self

    def decision_function(self, X):
        return self.m_.predict(np.asarray(X, float)).ravel()

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.5, self.classes_[1], self.classes_[0])


def _xgb(seed):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, n_jobs=1,
                         random_state=seed, eval_metric="logloss", verbosity=0)


# the paper's ten algorithms.  glmBoost (componentwise boosting of a linear model) is
# substituted by an L1-penalised logistic regression, which is the same sparse linear model
# class; this substitution is recorded in meta.yaml as an assumption.
ALGOS = {
    "pls": lambda s: PLSDA(2),
    "rf": lambda s: RandomForestClassifier(500, random_state=s, n_jobs=1),
    "lda": lambda s: LinearDiscriminantAnalysis(),
    "svm": lambda s: make_pipeline(StandardScaler(), SVC(probability=True, random_state=s)),
    "logistic": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "knn": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "xgboost": _xgb,
    "gbm": lambda s: GradientBoostingClassifier(random_state=s),
    "nnet": lambda s: make_pipeline(StandardScaler(),
                                    MLPClassifier((5,), max_iter=3000, random_state=s)),
    "glmboost": lambda s: make_pipeline(
        StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                                             max_iter=2000)),
}


class MultiAlgo(BaseEstimator, ClassifierMixin):
    """One estimator whose `algo` parameter switches between the paper's ten algorithms."""

    def __init__(self, algo="pls", random_state=0):
        self.algo, self.random_state = algo, random_state

    def fit(self, X, y):
        self.est_ = ALGOS[self.algo](self.random_state)
        self.est_.fit(np.asarray(X, float), np.asarray(y))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.est_.predict(np.asarray(X, float))

    def predict_proba(self, X):
        if hasattr(self.est_, "predict_proba"):
            return self.est_.predict_proba(np.asarray(X, float))
        raise AttributeError("no predict_proba")

    def decision_function(self, X):
        return self.est_.decision_function(np.asarray(X, float))
