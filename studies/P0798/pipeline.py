"""P0798 (doi:10.17179/excli2022-5602): the two fitted steps of the PARP1pred random-forest pipeline.

Released code, `2022-01-26-PARP1-TL-Deposit on Gitub.ipynb`, cell 112 (`model_building`), in order:

    X2 = remove_low_variance(X, threshold=0.01)                      # VarianceThreshold on all 2018 compounds
    X_train, X_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)
    ros = RandomOverSampler(sampling_strategy="not majority")
    X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)    # duplicates the 242 inactive compounds
    X_train = X_train_ros ; y_train = y_train_ros
    ...
    cv = cross_validate(model_cv, X_train, y_train, cv=5, scoring=cv_scoring)   # CV on the oversampled rows

so the variance filter sees every compound (L2) and the five cross-validation folds are cut out of the
*already duplicated* training matrix, which places copies of a validation compound in the training part (L5).

`VarThresh` is the released `remove_low_variance` as a fittable step. Oversampling uses rba4.steps.Oversample
around imblearn's RandomOverSampler with the released settings.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold


class VarThresh(BaseEstimator, TransformerMixin):
    """`remove_low_variance(input_data, threshold)` of the released notebook (cell 112), as a fittable stage.

    The rule is sklearn's VarianceThreshold for a positive threshold -- keep columns whose variance is
    strictly greater than it -- computed directly, because sklearn raises when a fold leaves no column above
    the threshold and a condition must still produce a prediction; `min_k` then keeps the most variable
    columns. On the data of this study the fallback never fires (see studies/P0798/results.json)."""
    def __init__(self, threshold=0.01, min_k=2):
        self.threshold, self.min_k = threshold, min_k

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        v = np.nanvar(X, axis=0)
        m = v > self.threshold
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:                             # never leave the model without features
            m = np.zeros(X.shape[1], bool); m[np.argsort(-v)[: self.min_k]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
