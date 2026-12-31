"""N0338 (doi:10.1371/journal.pone.0165508): the fitted steps of the dyslexia-risk classifier.

This paper is the cleanest case in the audit of selection on the reporting cross-validation with nothing
else attached.  Its feature selection is already inside the folds, and the authors say why:

  "Importantly, however, if the feature selection process is invoked on the whole dataset in one single
   step prior to training, it would result in a biased and overly optimistic estimate of the predictive
   performance.  To avoid such a situation, the feature selection algorithm was executed within each
   training fold, thus repeated in its entirety 10 x 100 times."

What is left on the outside is the size of the model:

  "In order to find the best classification model we then evaluated the classification accuracy of all
   possible classifiers as a function of the number of top-ranked features selected during training."

and the headline is the maximum of that function:

  "Among all classifiers, the best classification accuracy observed was 95.6% +/- 4.5%, obtained by using
   SVM-RFE to select 48 features from the original feature space".

So condition A reads the number of features off the same 10 x 100 cross-validation that reports the
accuracy, and condition B chooses it by an inner cross-validation of each training fold.  Nothing else
differs: the recursive elimination, the scaling and the classifier are fitted on the training rows of the
fold in both.

  scale  per-feature standardisation.  The paper does not say whether the features were scaled, and a
         maximum-margin classifier on features that mix milliseconds with degrees is not meaningful
         without it, so it is fitted inside every training fold in every condition and is not a leaking
         path.  Recorded as an assumption.                                                       (leak="")
  rfe    "we initiated the process with the full set of features, built the classifier on the training data
         and ranked the features by the square of the weight assigned by the SVM.  The lowest-ranked
         feature was then removed and the training process repeated, eliminating one feature at a time
         until all features were exhausted and a complete ranking of the original feature set was
         obtained."                                                                               (leak="")
  est    "maximum-margin classifiers using linear Support Vector Machines (SVMs) with sequential minimal
         optimization", i.e. SVC(kernel="linear"), which is libsvm's SMO.  The cost parameter is not given
         and is scikit-learn's default, as the plan requires of an unstated setting.
  the number of top-ranked features, read off the reported cross-validation                           (L6)
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVC

__all__ = ["SvmRfe", "RandomSelect", "rfe_ranking"]

_RANK_CACHE: dict = {}


def rfe_ranking(X, y, C=1.0):
    """The paper's recursive feature elimination: best-ranked feature first."""
    X = np.asarray(X, float)
    cols = list(range(X.shape[1]))
    dropped = []
    while cols:
        w = np.abs(SVC(kernel="linear", C=C).fit(X[:, cols], y).coef_[0]) ** 2
        dropped.append(cols.pop(int(np.argmin(w))))
    return np.array(dropped[::-1])


class SvmRfe(BaseEstimator, TransformerMixin):
    """Keep the `n_features` top-ranked features of an SVM-RFE run on the fitting rows.

    The ranking does not depend on `n_features`, so it is memoised on the exact bytes of the fitting rows
    and labels: a single outer fold is asked for all 168 model sizes, and in the corrected condition for
    all of them in each of five inner folds as well.
    """

    def __init__(self, n_features=48, C=1.0, cache=True):
        self.n_features, self.C, self.cache = n_features, C, cache

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        key = None
        if self.cache:
            h = hashlib.blake2b(np.ascontiguousarray(X, np.float64).tobytes(), digest_size=16)
            h.update(np.ascontiguousarray(y).tobytes())
            key = (X.shape, float(self.C), h.hexdigest())
        if key is not None and key in _RANK_CACHE:
            self.ranking_ = _RANK_CACHE[key]
        else:
            self.ranking_ = rfe_ranking(X, y, self.C)
            if key is not None:
                _RANK_CACHE[key] = self.ranking_
        m = np.zeros(X.shape[1], bool)
        m[self.ranking_[: int(self.n_features)]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class RandomSelect(BaseEstimator, TransformerMixin):
    """The paper's comparison arm: "we sampled n features from the full feature set uniformly at random in
    each training fold"."""

    def __init__(self, n_features=48, random_state=0):
        self.n_features, self.random_state = n_features, random_state

    def fit(self, X, y=None):
        p = np.asarray(X).shape[1]
        g = np.random.default_rng(self.random_state)
        m = np.zeros(p, bool)
        m[g.choice(p, int(self.n_features), replace=False)] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
