"""N0516 (doi:10.1038/s41598-024-65161-7): the four preprocessing steps of the paper, as steps that can be
fitted on one set of cells and applied to another.

The paper's text and its Figure 5 legend put all of them before the split:

    "This algorithm leverages existing data to generate synthetic data entries, rebalancing the beta:alpha
     ratio of the whole dataset from 2:1 to 1:1, thus improving model training. At this point, the dataset was
     divided into the 'training' and 'test' sets"
    "Preprocessing includes encoding categorical features, handling missing values, handling outliers, and
     scaling the data. The dataset is then rebalanced using SMOTE ... and it is split into training and test
     sets."

The released code does the opposite - it splits first and confines the scaler and SMOTE to the training rows -
and the published sample counts (970 training cells, 216 real test cells, 485 of each class after SMOTE) are
reproduced only by the code's order. `studies/N0516/notes.md` records that attribution. These classes are
therefore used for two purposes at once: condition A0 reproduces the code's order, and conditions A and B
measure what the order the text describes would have been worth, which is an upper bound and not the authors'
practice.

* `OutlierImpute` is "Outliers were detected using the scikit-learn LocalOutlierFactor function. Values
  identified as outliers were substituted with the average value of the feature using the scikit-learn
  SimpleImputer function." The released code runs LOF column by column with n_neighbors=200 and then imputes
  with the column mean. Both the neighbourhood and the mean come from the fitting cells. `fit_predict`, which
  the released code uses, cannot answer the question for a cell outside the fit, so the step is fitted with
  `novelty=True`, which can; `legacy=True` reproduces the released call exactly for condition A0.
* `MinMax` is scikit-learn's MinMaxScaler: the per-feature minimum and maximum come from the fitting cells.
* `TopKByXGB` is "the most important features were selected using the XGBoost built-in method
  .feature_importances_. These features were ordered from most to least important, and only the 116 most
  important features were used". The ranking comes from an XGBoost trained on the fitting cells and their
  labels, so it is a supervised step.
* SMOTE itself is `imblearn.over_sampling.SMOTE`, used through `rba4.steps.Oversample`.
"""
import hashlib

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler

__all__ = ["OutlierImpute", "MinMax", "TopKByXGB", "xgb", "CACHE"]

#: A bounded per-process memo. The inner cross-validation of condition B evaluates five feature counts on the
#: same training rows, and neither the 151 LocalOutlierFactor fits nor the XGBoost feature ranking depends on
#: the feature count, so without this they would be recomputed five times over. Keyed by the bytes of the
#: matrices involved, so a cache hit is the same computation and nothing else.
CACHE = {}
_CACHE_MAX = 48


def _key(*arrays):
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _memo(key, make):
    if key in CACHE:
        return CACHE[key]
    v = make()
    if len(CACHE) >= _CACHE_MAX:
        CACHE.pop(next(iter(CACHE)))
    CACHE[key] = v
    return v


def xgb(**kw):
    """The paper's classifier. The hyperparameters are held identical in every condition (see run.py)."""
    from xgboost import XGBClassifier
    p = dict(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
             reg_lambda=1.0, n_jobs=1, tree_method="hist", eval_metric="logloss", verbosity=0)
    p.update(kw)
    return XGBClassifier(**p)


class OutlierImpute(BaseEstimator, TransformerMixin):
    """Per-feature LocalOutlierFactor, then imputation of the flagged values with the feature's mean.

    n_neighbors: the released code's 200.
    legacy:      reproduce the released call literally (LOF.fit_predict on the matrix being transformed, which
                 has no out-of-sample form); used only by condition A0.
    skip:        the released `DataTransform` loops `for i in range(0, len(list(x.iloc[:,5:].columns)))`, so the
                 first five columns of the matrix it is handed get no outlier handling at all. By the time it is
                 called the identifier columns have already been dropped, so those five are real features -
                 glucose, age, BMI, insulin_SI and g_barycenter. This is not a judgement about whether the skip
                 was intended; it is what the released code does, and reproducing it is what makes the
                 reconstruction exact: with skip=5 the scaled matrices agree with the authors' own deposited
                 released_X_train.csv and released_X_test.csv to 3.9e-14 and 4.4e-16, and with skip=0 they
                 differ by up to 0.51 on a 0-1 scale. Held identical in every condition, so no Delta depends
                 on it.
    """

    def __init__(self, n_neighbors=200, legacy=False, skip=5):
        self.n_neighbors, self.legacy, self.skip = n_neighbors, legacy, skip

    def _fit(self, X):
        k = min(self.n_neighbors, max(2, len(X) - 1))
        lof, mean = [None] * self.skip, np.full(X.shape[1], np.nan)
        for j in range(self.skip, X.shape[1]):
            col = X[:, j:j + 1]
            if self.legacy:
                flag = LocalOutlierFactor(n_neighbors=k).fit_predict(col) == 1
                lof.append(None)
            else:
                m = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(col)
                lof.append(m)
                flag = m.predict(col) == 1
            mean[j] = col[flag, 0].mean() if flag.any() else col[:, 0].mean()
        return lof, mean

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.key_ = _key(X, np.array([self.n_neighbors, int(self.legacy), self.skip]))
        self.lof_, self.mean_ = _memo(("lof", self.key_), lambda: self._fit(X))
        return self

    def _transform(self, X):
        out = X.copy()
        for j in range(self.skip, X.shape[1]):
            col = X[:, j:j + 1]
            if self.legacy:
                keep = LocalOutlierFactor(n_neighbors=min(self.n_neighbors, max(2, len(col) - 1))
                                          ).fit_predict(col) == 1
            else:
                keep = self.lof_[j].predict(col) == 1
            out[~keep, j] = self.mean_[j]
        return out

    def transform(self, X):
        X = np.asarray(X, float)
        return _memo(("lof_t", self.key_, _key(X)), lambda: self._transform(X)).copy()


class MinMax(BaseEstimator, TransformerMixin):
    """scikit-learn's MinMaxScaler, written out so that the fitted statistics are visible in the record."""

    def fit(self, X, y=None):
        self.s_ = MinMaxScaler().fit(np.asarray(X, float))
        return self

    def transform(self, X):
        return self.s_.transform(np.asarray(X, float))


class TopKByXGB(BaseEstimator, TransformerMixin):
    """Keep the k features with the largest XGBoost `feature_importances_` on the fitting cells."""

    def __init__(self, k=116, random_state=0):
        self.k, self.random_state = k, random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        y = np.asarray(y)
        # the ranking does not depend on k, so the five feature counts of the grid share one XGBoost fit
        self.importance_ = _memo(("rank", _key(X, y), int(self.random_state)),
                                 lambda: np.asarray(xgb(random_state=int(self.random_state))
                                                    .fit(X, y).feature_importances_, float))
        k = min(int(self.k), X.shape[1])
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[np.argsort(-self.importance_, kind="stable")[:k]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
