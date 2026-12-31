"""N0150 (doi:10.3390/diagnostics12040821): the three fitted steps of the COVID-19 symptom classifier.

The paper's order, from Section 2 ("The steps were importing dependencies, loading the dataset, data analysis,
feature selection, data balancing, data splitting, modeling, ..."), is

  vthresh  the 80% variance threshold of Section 2.2, which "found out that the attributes wearing masks and
           sanitization from the market exceeded the threshold" and leaves 18 features                   (L2)
  select   the Pearson-correlation screen of Section 2.2 and Table 3, "applied to measure the correlation of
           the attributes to the target variable", whose outcome is the 16-feature set the paper names     (L1)
  smote    "the SMOTE function was imported and was applied to the dataset", taking 5,434 rows to 8,766     (L5)

and only then "we divided the dataset using a ratio of 7:3".

`PCCWho` reproduces the paper's stated rule: keep every predictor positively correlated with the COVID-19
column, and of the negatively correlated ones keep those the WHO lists as symptoms. The sign of the
correlation is the data-dependent half and is what makes the step L1; the WHO list is a fixed external
reference and is not. The paper's Table 5 (the WHO list it cites) names fever, cough, fatigue, loss of smell,
loss of taste, sore throat, headache, diarrhoea, rashes, red eyes and the serious respiratory symptoms, which
does **not** literally cover "Running Nose" and does cover "Gastrointestinal" (diarrhoea), yet the final
16-feature list in Section 2.2 keeps runny nose and drops gastrointestinal. The whitelist below is therefore
taken from the paper's own 16-feature list rather than from Table 5, and that is recorded as an assumption.

`n_selected_all_samples` in results.json is the size of this step's output under the authors' order.
"""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# the 20 predictors, in deposit order, with the trailing spaces of two column names stripped
COLUMNS = ["Breathing Problem", "Fever", "Dry Cough", "Sore throat", "Running Nose", "Asthma",
           "Chronic Lung Disease", "Headache", "Heart Disease", "Diabetes", "Hyper Tension", "Fatigue",
           "Gastrointestinal", "Abroad travel", "Contact with COVID Patient", "Attended Large Gathering",
           "Visited Public Exposed Places", "Family working in Public Exposed Places", "Wearing Masks",
           "Sanitization from Market"]

# the negatively correlated predictors the paper keeps "with respect to the symptoms declared by the WHO"
WHO_KEEP = ["Running Nose", "Headache", "Fatigue"]

# Section 2.2: the two columns the variance threshold removes (constant in the whole deposit)
CONSTANT = ["Wearing Masks", "Sanitization from Market"]

# Section 2.4, the random-forest grid, and Table 7 row 1, the configuration it selected
RF_GRID = {"est__criterion": ["gini", "entropy"], "est__max_depth": [2, 3, 5, 10, 20],
           "est__min_samples_leaf": [5, 10, 20, 50, 100], "est__n_estimators": [100, 200, 300],
           "est__bootstrap": [True, False]}
RF_BEST = dict(criterion="gini", max_depth=20, min_samples_leaf=5, n_estimators=200, bootstrap=False)


class VarThresh(BaseEstimator, TransformerMixin):
    """Scikit-learn's documented 80% recipe: drop a feature whose variance is at or below .8*(1-.8) = 0.16."""

    def __init__(self, threshold=0.8 * (1 - 0.8)):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.mask_ = np.asarray(X, float).var(0, ddof=0) > self.threshold
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class PCCWho(BaseEstimator, TransformerMixin):
    """Keep positively correlated predictors, plus the negatively correlated ones on a fixed external list.

    `prefilter` is the boolean mask the preceding variance threshold leaves, over the original 20 columns; it
    is used only to line the external whitelist up with this step's input columns, and the assertion below
    fails if the upstream step ever drops a different number of columns.
    """

    def __init__(self, who=(), names=(), prefilter=None):
        self.who, self.names, self.prefilter = who, names, prefilter

    def fit(self, X, y):
        X = np.asarray(X, float)
        pre = np.ones(len(self.names), bool) if self.prefilter is None else np.asarray(self.prefilter, bool)
        assert X.shape[1] == int(pre.sum()), (X.shape, int(pre.sum()))
        names_in = [n for n, k in zip(self.names, pre) if k]
        whitelist = np.array([n in set(self.who) for n in names_in])
        y = np.asarray(y, float)
        Xc = X - X.mean(0)
        yc = y - y.mean()
        den = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
        r = np.divide(Xc.T @ yc, den, out=np.zeros(X.shape[1]), where=den > 0)
        self.r_ = r
        self.names_in_ = np.array(names_in)
        self.mask_ = (r > 0) | whitelist
        if self.mask_.sum() < 1:                       # never reached on this data; keeps the step total
            self.mask_ = np.argsort(-r) == 0
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class Smote(BaseEstimator):
    """imbalanced-learn SMOTE, original rows first (which `rba4.core.transform_fold` relies on and asserts)."""

    def __init__(self, k_neighbors=5, random_state=0):
        self.k_neighbors, self.random_state = k_neighbors, random_state

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTE
        k = min(self.k_neighbors, int(np.bincount(np.asarray(y, int)).min()) - 1)
        s = SMOTE(k_neighbors=max(1, k), random_state=self.random_state)
        return s.fit_resample(np.asarray(X, float), np.asarray(y))


def rf(**kw):
    p = dict(RF_BEST, random_state=0, n_jobs=1)
    p.update(kw)
    return RandomForestClassifier(**p)


def rf_gridsearch(cv=10, n_jobs=1):
    """The paper's own search: GridSearchCV over the Section 2.4 grid with 10-fold CV, on the training rows."""
    grid = {k.replace("est__", ""): v for k, v in RF_GRID.items()}
    return GridSearchCV(RandomForestClassifier(random_state=0, n_jobs=1), grid, cv=cv,
                        scoring="accuracy", n_jobs=n_jobs, refit=True)
