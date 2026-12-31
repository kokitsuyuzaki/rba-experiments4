"""Steps of P0849 (SMENN-Hybrid): column-mean filling, the paper's SMOTE, ENN cleaning, gradient boosting.

The paper's order (Materials and methods, "Class balancing Pipeline Execution") is: separate X and y ->
apply SMOTE-ENN to the whole table -> split 80/20 -> train and test. Two steps therefore see every sample:
the column means used to fill the "physiologically implausible" entries, and SMOTE-ENN.

SMOTE and ENN are separated here because the shared evaluation library's resampling contract requires the
original rows back unchanged (so that they can be divided between the training and the held-out part), while
ENN deletes rows. SMOTE is the Stage, which is what carries the leak the paper admits ("synthetic samples
could overlap across partitions"); the ENN cleaning is applied to whatever training rows the fold hands over,
in every condition alike. imblearn's SMOTEENN is SMOTE followed by ENN on the resampled table, so inside a
fold (condition B) `Smote` + `EnnFit` is exactly SMOTE-ENN on the training rows. `paper_split` below runs the
same two steps on the whole table for condition A0.

ENN is given sampling_strategy="all", which is imblearn's own default inside SMOTEENN and is what the paper
describes: "ENN (Edited Nearest Neighbors) removes samples (from both classes) that differ from the majority
of their neighbors". Its other setting, "auto", edits the majority class only.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone


def dyn_k(y):
    """"smote_k_neighbors = max(1, min(2, min_class_count - 1))" (Materials and methods)."""
    return int(max(1, min(2, np.unique(y, return_counts=True)[1].min() - 1)))


class ColMean(BaseEstimator, TransformerMixin):
    """Fill NaN in `cols` with the mean of the fitting rows ("replaced with respective column means").

    `zero_in_mean=True` is the other reading of that sentence, the mean of the column with the missing
    entries left in as zeros (what `Series.replace(0, Series.mean())` computes); it is reported as a
    sensitivity in results.json, never as the main figure.
    """

    def __init__(self, cols=(), zero_in_mean=False):
        self.cols, self.zero_in_mean = cols, zero_in_mean

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        f = (lambda v: np.nansum(v) / len(v)) if self.zero_in_mean else np.nanmean
        self.mu_ = {int(c): float(f(X[:, c])) for c in self.cols}
        return self

    def transform(self, X):
        X = np.array(X, float, copy=True)
        for c, m in self.mu_.items():
            v = X[:, c]
            v[~np.isfinite(v)] = m
        return X


class Smote(BaseEstimator):
    """SMOTE with the paper's dynamic k; the original rows come back first and unchanged."""

    def __init__(self, random_state=0, k=None):
        self.random_state, self.k = random_state, k

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTE
        y = np.asarray(y)
        if np.unique(y).size < 2:
            return np.asarray(X), y
        k = self.k or dyn_k(y)
        return SMOTE(k_neighbors=k, random_state=self.random_state).fit_resample(np.asarray(X, float), y)


class EnnFit(BaseEstimator, ClassifierMixin):
    """ENN cleaning of the training rows, then the estimator. `enn=False` leaves the rows alone."""

    def __init__(self, est=None, enn=True, random_state=0):
        self.est, self.enn, self.random_state = est, enn, random_state

    def fit(self, X, y):
        from imblearn.under_sampling import EditedNearestNeighbours
        X, y = np.asarray(X, float), np.asarray(y)
        self.n_in_ = len(y)
        if self.enn and np.unique(y).size > 1:
            Xe, ye = EditedNearestNeighbours(sampling_strategy="all").fit_resample(X, y)
            if np.unique(ye).size > 1 and len(ye) > 10:
                X, y = Xe, ye
        self.n_fit_ = len(y)
        self.est_ = clone(self.est)
        if "random_state" in self.est_.get_params():
            self.est_.set_params(random_state=self.random_state)
        self.est_.fit(X, y)
        self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(np.asarray(X, float))

    def predict_proba(self, X):
        return self.est_.predict_proba(np.asarray(X, float))


def paper_split(X, y, impute_cols, est, seed=42, stratify=True, test_size=0.2, enn=True,
                k=None, enn_strategy="all", zero_in_mean=False):
    """Condition A0: the paper's own order, including the evaluation of synthetic samples.

    column means over every row -> SMOTE-ENN over every row -> 80/20 split -> fit -> score the 20%.
    """
    from imblearn.under_sampling import EditedNearestNeighbours
    from sklearn.model_selection import train_test_split
    C = ColMean(impute_cols, zero_in_mean).fit(X)
    Z = C.transform(X)
    n = len(y)
    # imblearn's SMOTEENN is SMOTE followed by ENN on the resampled table; spelling it out keeps the row
    # provenance, so that the synthetic rows in the test part can be counted and removed afterwards.
    Xs, ys = Smote(random_state=seed, k=k).fit_resample(Z, np.asarray(y))
    if enn:
        e = EditedNearestNeighbours(sampling_strategy=enn_strategy)
        Xb, yb = e.fit_resample(Xs, ys)
        real = np.asarray(e.sample_indices_) < n
    else:
        Xb, yb, real = Xs, ys, np.arange(len(ys)) < n
    i = np.arange(len(yb))
    tr, te = train_test_split(i, test_size=test_size, random_state=seed, stratify=yb if stratify else None)
    e = clone(est)
    if "random_state" in e.get_params():
        e.set_params(random_state=seed)
    e.fit(Xb[tr], yb[tr])
    p = e.predict(Xb[te])
    s = e.predict_proba(Xb[te])[:, 1]
    return dict(index=te, y=yb[te], score=s, pred=p, fold=np.zeros(len(te), int),
                params=[{}], selected=[None], n_balanced=int(len(yb)), n_test=int(len(te)),
                n_real_balanced=int(real.sum()), real_mask=real[te])
