"""N0350 (doi:10.1371/journal.pntd.0002298): the two fitted steps of the three-phase dengue classifier.

The paper is unusual in publishing both arms of the comparison this audit makes.  Its Results say

  "For the classification of dengue disease phases, 2-level cross-validation using all of the data on the
   HG focus chips returned a Normalized Accuracy Estimate = 88%.  The 1-level cross-validation returned a
   top model which used 65 variables and yielded a Normalized Correction Rate of 91%"

and its Methods say which of the two the headline is:

  "Following the 2-level cross-validation method, the 1-Level Cross-Validation was used to evaluate
   multiple models and to select the best model to deploy."

So the 91% in the section heading "Genomic signatures predictive of 3 dengue disease phases with 91%
accuracy" is the best of many models measured on the cross-validation that reports it, and the paper's own
nested estimate of the same pipeline is 88%.

Steps:

  anova  "the 2-level nested cross validation process used ANOVA or Shrinking Centroid to filter the data.
          Multiple groups of variables with specified sizes were evaluated."                           (L1)
  est    "The best classification model was determined by running the following classifiers: K-nearest
          neighbors with 1-25 neighbors, Nearest Centroid, Discriminant Analysis, and Support Vector
          Machine."
  the choice among those classifiers and variable counts, read off the 1-level cross-validation          (L6)

What the text leaves open, and what this reimplementation assumes
----------------------------------------------------------------
* Partek's Model Selection applies its filter inside each training fold.  Whether the 91% model's filter
  did, or whether it used the all-sample multi-way ANOVA gene lists the Results section builds elsewhere,
  is not stated.  Both readings are measured: condition A fits the filter on every sample, condition
  C_anova fits it in the fold while still choosing the model on the reporting loop, and B does both
  honestly.
* The filter is one-way ANOVA on the three phases.  The paper's gene-discovery sections use a multi-way
  ANOVA with subject, scan date, serotype, stage and severity as factors, but a model-selection filter
  ranks variables by their relation to the class being predicted, which is the phase.
* The number of folds, the variable-set sizes and the SVM's cost are not given.  Ten stratified folds,
  the sizes in `run.py`'s grid and scikit-learn's defaults stand in, identically in every condition.
* The paper's figures are "Normalized Accuracy Estimate" and "Normalized Correction Rate", which in Partek
  are averaged over the classes.  The class-averaged figure is `balanced_accuracy` here and is recorded
  beside the plain accuracy for every condition.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.svm import SVC

__all__ = ["AnovaSelect", "ChoiceClassifier", "CANDIDATES", "candidate_names"]

_P_CACHE: dict = {}


class AnovaSelect(BaseEstimator, TransformerMixin):
    """Keep the `k` variables with the smallest one-way ANOVA p-value across the classes.

    The p-values depend only on the fitting rows, so they are memoised on the exact bytes of those rows:
    the inner cross-validation of the corrected conditions asks for the same fit once per candidate model,
    and there are nearly two hundred candidates.
    """

    def __init__(self, k=65, cache=True):
        self.k, self.cache = k, cache

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        key = None
        if self.cache:
            h = hashlib.blake2b(np.ascontiguousarray(X, np.float32).tobytes(), digest_size=16)
            h.update(np.ascontiguousarray(y).tobytes())
            key = (X.shape, h.hexdigest())
        if key is not None and key in _P_CACHE:
            self.p_ = _P_CACHE[key]
        else:
            groups = [X[y == c] for c in np.unique(y)]
            self.p_ = np.nan_to_num(stats.f_oneway(*groups).pvalue, nan=1.0)
            if key is not None:
                _P_CACHE[key] = self.p_
        m = np.zeros(X.shape[1], bool)
        m[np.argsort(self.p_, kind="stable")[: int(self.k)]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


#: the paper's four classifier families, "K-nearest neighbors with 1-25 neighbors, Nearest Centroid,
#: Discriminant Analysis, and Support Vector Machine"
CANDIDATES = ([(f"knn{k}", KNeighborsClassifier(n_neighbors=k)) for k in range(1, 26)]
              + [("nearest_centroid", NearestCentroid()),
                 ("discriminant_analysis", LinearDiscriminantAnalysis()),
                 ("svm_linear", SVC(kernel="linear"))])


def candidate_names():
    return [n for n, _ in CANDIDATES]


class ChoiceClassifier(BaseEstimator, ClassifierMixin):
    """One classifier out of `CANDIDATES`, chosen by the integer `choice`.

    Every candidate exposes the same `predict_proba`, so that the scorer the selection uses sees the same
    kind of score whichever family is in play: a probability where the estimator has one, a softmax of the
    decision function where it has that, and a one-hot of the prediction otherwise (nearest centroid).
    """

    def __init__(self, choice=0, random_state=0):
        self.choice, self.random_state = choice, random_state

    def fit(self, X, y):
        name, est = CANDIDATES[int(self.choice)]
        e = clone(est)
        if "random_state" in e.get_params():
            e.set_params(random_state=self.random_state)
        self.name_ = name
        self.est_ = e.fit(X, y)
        self.classes_ = np.asarray(self.est_.classes_)
        return self

    def predict(self, X):
        return self.est_.predict(X)

    def predict_proba(self, X):
        if hasattr(self.est_, "predict_proba"):
            return np.asarray(self.est_.predict_proba(X), float)
        if hasattr(self.est_, "decision_function"):
            d = np.asarray(self.est_.decision_function(X), float)
            if d.ndim == 1:
                d = np.column_stack([-d, d])
            e = np.exp(d - d.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)
        p = np.asarray(self.est_.predict(X))
        out = np.zeros((len(p), len(self.classes_)))
        out[np.arange(len(p)), np.searchsorted(self.classes_, p)] = 1.0
        return out
