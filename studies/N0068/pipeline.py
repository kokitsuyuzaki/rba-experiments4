"""N0068 (doi:10.1038/s41598-026-35451-3): the causal-guided ensemble voting classifier (CGEVC).

Two learned steps precede the classifier in the published pipeline:

  smote   SMOTE oversampling of the whole 918-row table                            (L5)
  ate     the features kept are those with the largest average treatment effect on
          the outcome, estimated on the whole table                                (L1)

`CausalATE` is a transcription of notebook 08 (`08_causal_voting_cgevc.ipynb`, cells 5-15 and 19-20):
for every column in turn, a random forest predicting that column from the others is fitted on an
internal 80/20 split; the features whose cumulative importance reaches 0.80 are taken as confounders;
the average treatment effect is the treatment coefficient of an ordinary least squares regression of
the outcome on the treatment and those confounders, which is what DoWhy's `backdoor.linear_regression`
estimator returns. Reproducing it on the authors' own augmented table gives all eleven of their printed
ATE values to six decimal places and the same confounder set for every treatment.

The paper states a threshold of 0.1, but the authors' own value for `oldpeak` is 0.0926 and they kept it,
so their realised rule is the six largest |ATE|; `n_keep=6` reproduces their feature set exactly and is a
rule that can be re-applied inside a fold. This is recorded as an assumption of the audit.
"""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier as RFC

ATE_THRESHOLD = 0.1
CGEVC_FEATURES = ["exang", "slope", "fbs", "cp", "sex", "oldpeak"]   # the authors' six, |ATE| order
AUTHOR_ATE = {"exang": 0.3598943115005685, "slope": 0.3260331945325036, "fbs": 0.2566511274753762,
              "cp": 0.16518939637705504, "sex": 0.12740686298078718, "oldpeak": 0.09258813631452134,
              "restecg": 0.037509856459447155, "age": 0.004582546533643872,
              "thalach": -0.0023788670771845988, "trestbps": 0.0011877171029869293,
              "chol": -0.0008923672941786309}


class CausalATE(BaseEstimator, TransformerMixin):
    """Keep the `n_keep` features with the largest |ATE| on the outcome, estimated on the fitted rows."""
    def __init__(self, continuous=(), n_keep=6, threshold=ATE_THRESHOLD, rf_state=42, split_state=123):
        self.continuous, self.n_keep = continuous, n_keep
        self.threshold, self.rf_state, self.split_state = threshold, rf_state, split_state

    def fit(self, X, y=None):
        X = np.asarray(X, float); t = np.asarray(y, float)
        p = X.shape[1]
        ate = np.zeros(p); conf = []
        for j in range(p):
            other = [k for k in range(p) if k != j]
            A, B, a, _ = train_test_split(X[:, other], X[:, j], test_size=0.2, random_state=self.split_state)
            rf = (RandomForestRegressor if j in tuple(self.continuous) else RandomForestClassifier)(
                random_state=self.rf_state, n_jobs=1)
            rf.fit(A, a)
            o = np.argsort(-rf.feature_importances_, kind="stable")
            cum = np.cumsum(rf.feature_importances_[o])
            c = [other[k] for k in o[cum <= 0.80]]
            conf.append(c)
            M = np.column_stack([np.ones(len(X)), X[:, j]] + [X[:, k] for k in c])
            ate[j] = np.linalg.lstsq(M, t, rcond=None)[0][1]
        self.ate_, self.confounders_ = ate, conf
        keep = np.argsort(-np.abs(ate), kind="stable")[: self.n_keep]
        self.mask_ = np.zeros(p, bool); self.mask_[np.sort(keep)] = True
        self.above_threshold_ = np.abs(ate) >= self.threshold
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class IntSmote(BaseEstimator):
    """SMOTE with the integer columns cast back to integers.

    imblearn preserves the dtypes of a DataFrame it is handed, so the authors' int64 columns were
    truncated in their released table: every column of combined_statslogExcluded_SMOTE.csv except
    oldpeak holds whole numbers. Reproducing that is necessary as well as faithful, because the causal
    step fits a classifier to the discrete columns.
    """
    def __init__(self, int_cols=(), random_state=42):
        self.int_cols, self.random_state = int_cols, random_state

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTE
        Xr, yr = SMOTE(random_state=self.random_state).fit_resample(np.asarray(X, float),
                                                                    np.asarray(y))
        Xr = np.asarray(Xr, float)
        for j in tuple(self.int_cols):
            Xr[:, j] = np.trunc(Xr[:, j])           # astype(int64) truncates toward zero
        return Xr, yr


def cgevc():
    """The soft voting ensemble of notebook 08 cell 23, with the authors' settings."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    return VotingClassifier(
        estimators=[("xgb", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1)),
                    ("lgbm", LGBMClassifier(random_state=42, verbose=-1, n_jobs=1)),
                    ("rf", RFC(random_state=42, n_jobs=1)),
                    ("logreg", LogisticRegression(max_iter=1000)),
                    ("knn", KNeighborsClassifier(n_neighbors=5))],
        voting="soft", n_jobs=1)
