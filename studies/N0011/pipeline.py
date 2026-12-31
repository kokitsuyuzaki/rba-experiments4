"""N0011 (doi:10.1016/j.heliyon.2024.e40772): the paper's own steps, each fittable on one set of samples.

Released code: https://github.com/Evolved-Bio/MLProteomicsCellCompoFeatureSelection, `Code3_basic_ML.py`.
Step 4 fits `SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))` on the *whole* combined
matrix (raw intensities, before any scaling) and keeps the proteins whose impurity importance exceeds the mean;
step 5 then transposes the selected matrix, fits `StandardScaler` on all 53 samples, and only afterwards takes
`train_test_split(test_size=0.3, random_state=42)`. The grid search inside step 5 is fitted on the training 70 %
only (`grid_search.fit(X_train, y_train)`), so the hyperparameter search is *not* a leak and is reproduced here
inside whatever training rows each condition gives the estimator.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import GridSearchCV, KFold

GRID = {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4]}


class RFImportance(BaseEstimator, TransformerMixin):
    """SelectFromModel with a RandomForest and the mean-importance threshold, as in step 4 of the released code."""

    def __init__(self, n_estimators=100, random_state=0):
        self.n_estimators, self.random_state = n_estimators, random_state

    def fit(self, X, y):
        est = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state)
        self.sel_ = SelectFromModel(estimator=est).fit(np.asarray(X, float), np.asarray(y))
        self.mask_ = self.sel_.get_support()
        if self.mask_.sum() < 1:                      # never observed; keeps the fold runnable
            self.mask_ = np.zeros(X.shape[1], bool); self.mask_[0] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class TunedRF(BaseEstimator, ClassifierMixin):
    """Random forest with the paper's grid search: 3-fold KFold on the rows it is fitted on, scored by accuracy."""

    def __init__(self, random_state=0, n_splits=3, n_jobs=1):
        self.random_state, self.n_splits, self.n_jobs = random_state, n_splits, n_jobs

    def fit(self, X, y):
        cv = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        g = GridSearchCV(RandomForestClassifier(random_state=self.random_state), GRID, cv=cv,
                         scoring="accuracy", n_jobs=self.n_jobs)
        g.fit(np.asarray(X, float), np.asarray(y))
        self.search_, self.best_, self.cv_score_ = g, g.best_params_, float(g.best_score_)
        self.est_ = g.best_estimator_; self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(np.asarray(X, float))

    def predict_proba(self, X):
        return self.est_.predict_proba(np.asarray(X, float))
