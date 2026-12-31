"""N0428 (doi:10.3390/ijms25042102): the four fitted steps of the CuMiDa leukaemia classification.

The paper's order of operations, for the 64-sample five-class Leukemia CuMiDa dataset whose 100% accuracy the
abstract leads with:

  minmax   "The genes underwent a normalization process employing the min-max normalization method, which
            scales their values to a standardized range between zero and one."         (Methods 3.1)      L2
  smote    SMOTE / BorderlineSMOTE-1 / BorderlineSMOTE-2 / KMeansSMOTE / SVM-SMOTE, or none ("Baseline")
                                                                                       (Results 2.1)      L5
  pca      "Principal Component Analysis (PCA) was additionally employed to condense the input features,
            limiting them to only 50 genes."                                            (Results 2.1)     L3
  est      one of six ensemble classifiers, with the parameters of Table 3              (Results 2.1)
  tuning   the reported figure is the largest of the 36 cells of Table 4                 (Abstract)        L6

`OverSampler` and `EnsembleChoice` exist so that the oversampler and the classifier are both *parameters* of
one pipeline, which is what lets `rba4.run_conditions` treat the choice between them as a fitted step
("tuning") and move it inside the folds in condition B.

Both are deliberately defensive about small classes. The minority class has eight samples in all; inside a
10-fold training part it has about seven, and inside an inner cross-validation fold about five or six. Every
SMOTE variant needs more neighbours than that at some point, and KMeansSMOTE needs a cluster with a minority
majority. `OverSampler` retries with smaller neighbourhoods and, if the sampler still refuses, falls back to
plain duplication of the minority class, recording which happened in `self.fallback_`. The same rule applies
in every condition, so it cannot favour one arm; `run.py` writes the fallback counts to results.json.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

#: the six oversampling settings of Table 4, in the table's own order
SAMPLERS = ["none", "smote_b1", "smote_b2", "smote", "smote_kn", "svm_smote"]
#: the six ensemble classifiers of Table 4, with the parameters Table 3 lists
ENSEMBLES = ["bagging", "rf", "stacking", "hard_voting", "soft_voting", "xgboost"]
#: the cell the abstract reports: "SVM-SMOTE, along with the random forests classifier, achieved the highest
#: results, with a reporting accuracy of 100%"
PUBLISHED_CELL = ("svm_smote", "rf")


def _bases(seed=0):
    """The three base classifiers the stacking and both voting ensembles share (Table 3)."""
    return [("svm", SVC(C=1.0, kernel="rbf", degree=3, gamma="auto", tol=0.001, cache_size=200,
                        probability=True, random_state=seed)),
            ("dt", DecisionTreeClassifier(criterion="gini", splitter="best", max_depth=None,
                                          min_samples_split=2, min_samples_leaf=1, random_state=seed)),
            ("lr", LogisticRegression(solver="newton-cg", max_iter=200))]


class EnsembleChoice(BaseEstimator, ClassifierMixin):
    """One of the six ensemble classifiers of Table 4, selected by `which`."""

    def __init__(self, which="rf", random_state=0):
        self.which, self.random_state = which, random_state

    def _build(self):
        s = self.random_state
        if self.which == "bagging":
            return BaggingClassifier(n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=True,
                                     bootstrap_features=False, random_state=s)
        if self.which == "rf":
            return RandomForestClassifier(n_estimators=100, criterion="gini", min_samples_split=2,
                                          bootstrap=True, random_state=s)
        if self.which == "stacking":
            return StackingClassifier(estimators=_bases(s), final_estimator=LogisticRegression(max_iter=200),
                                      cv=3)
        if self.which == "gradient_boosting":
            return GradientBoostingClassifier(loss="log_loss", learning_rate=0.1, n_estimators=100,
                                              subsample=1.0, criterion="friedman_mse", min_samples_split=2,
                                              min_samples_leaf=1, random_state=s)
        if self.which == "hard_voting":
            return VotingClassifier(estimators=_bases(s), voting="hard")
        if self.which == "soft_voting":
            return VotingClassifier(estimators=_bases(s), voting="soft")
        if self.which == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(booster="gbtree", learning_rate=0.3, gamma=0, max_depth=6,
                                 sampling_method="uniform", random_state=s, n_jobs=1,
                                 eval_metric="mlogloss", verbosity=0)
        raise ValueError(self.which)

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.est_ = self._build()
        self.est_.fit(np.asarray(X, float), yi)         # integer labels: XGBoost requires 0..K-1
        return self

    def predict(self, X):
        return self.classes_[self.est_.predict(np.asarray(X, float))]

    def predict_proba(self, X):
        """A class score for every estimator, so that one metrics contract covers all six.

        Hard voting has no probability of its own; its score here is the share of the three base classifiers
        that voted for each class, which is the only ranking that estimator defines. Accuracy, which is the
        paper's metric, does not depend on it; the AUROC recorded beside accuracy for hard voting is
        therefore coarser than for the others and `notes.md` says so.
        """
        X = np.asarray(X, float)
        if hasattr(self.est_, "predict_proba"):
            return self.est_.predict_proba(X)
        votes = np.asarray(self.est_.transform(X))          # (n_samples, n_base) of predicted class indices
        k = len(self.classes_)
        return np.stack([(votes == j).mean(1) for j in range(k)], axis=1)


class OverSampler(BaseEstimator):
    """One of the six oversampling settings of Table 4. Original rows first, synthetic rows after.

    "Once the oversampling techniques are applied, the quantity of training samples for every class across all
    datasets is adjusted to match the highest counts of the majority classes in the original datasets."
    -- that is imbalanced-learn's default sampling_strategy, which brings every class up to the largest.
    """

    def __init__(self, kind="svm_smote", random_state=0):
        self.kind, self.random_state = kind, random_state

    def _candidates(self):
        """The sampler as the paper parameterises it, then progressively smaller neighbourhoods."""
        from imblearn.over_sampling import BorderlineSMOTE, KMeansSMOTE, SMOTE, SVMSMOTE
        s = self.random_state
        if self.kind == "smote":
            return [SMOTE(k_neighbors=a, random_state=s) for a in (5, 3, 2, 1)]
        if self.kind == "smote_b1":
            return [BorderlineSMOTE(kind="borderline-1", k_neighbors=a, m_neighbors=b, random_state=s)
                    for a, b in ((5, 10), (3, 6), (2, 4), (1, 2))]
        if self.kind == "smote_b2":
            return [BorderlineSMOTE(kind="borderline-2", k_neighbors=a, m_neighbors=b, random_state=s)
                    for a, b in ((5, 10), (3, 6), (2, 4), (1, 2))]
        if self.kind == "smote_kn":
            return [KMeansSMOTE(k_neighbors=a, cluster_balance_threshold=t, random_state=s)
                    for a, t in ((5, "auto"), (3, 0.0), (2, 0.0), (1, 0.0))]
        if self.kind == "svm_smote":
            return [SVMSMOTE(k_neighbors=a, m_neighbors=b, random_state=s)
                    for a, b in ((5, 10), (3, 6), (2, 4), (1, 2))]
        raise ValueError(self.kind)

    def fit_resample(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.fallback_ = ""
        if self.kind == "none":
            return X, y
        for rank, cand in enumerate(self._candidates()):
            try:
                Xr, yr = clone(cand).fit_resample(X, y)
                if len(Xr) >= len(X) and np.allclose(np.asarray(Xr)[: len(X)], X):
                    self.fallback_ = "" if rank == 0 else f"{self.kind}_smaller_k"
                    return np.asarray(Xr), np.asarray(yr)
            except Exception:
                continue
        # every variant refused: duplicate the minority classes at random, which is what SMOTE degenerates to
        self.fallback_ = "duplicate"
        r = np.random.default_rng(self.random_state)
        c, n = np.unique(y, return_counts=True)
        extra = np.concatenate([r.choice(np.flatnonzero(y == a), n.max() - m) for a, m in zip(c, n)]
                               + [np.array([], int)])
        i = np.concatenate([np.arange(len(y)), extra.astype(int)])
        return X[i], y[i]


class MinMax(BaseEstimator):
    """Per-gene min-max scaling to [0, 1]; the fitted quantities are the column min and range.

    A held-out sample is mapped by the *training* min and range and may therefore fall outside [0, 1]; that
    is the honest extension and is what condition B applies. The paper's own sentence describes the scaling
    as a property of the dataset ("scales their values to a standardized range between zero and one"), which
    only holds exactly when the extremes of every gene are inside the fitting set.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.min_ = X.min(0)
        rng = X.max(0) - self.min_
        self.range_ = np.where(rng > 0, rng, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.min_) / self.range_


def grid():
    """The 6 x 6 table the reported maximum is taken over."""
    return {"smote__kind": list(SAMPLERS), "est__which": list(ENSEMBLES)}


def accuracy_scorer(y, score):
    """Pooled accuracy, the quantity Table 4 maximises; used by the inner selection of condition B.

    `oof` hands the scorer whatever `score_of` produced, which here is a class-probability matrix for five
    classes, or the predicted label itself if an estimator ever declines to give one. Both shapes are handled.
    """
    s = np.asarray(score)
    cls = np.unique(y)
    if s.ndim == 2 and s.shape[1] == len(cls):
        return float(np.mean(cls[s.argmax(1)] == y))
    return float(np.mean(s == y))
