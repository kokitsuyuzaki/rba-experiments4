"""N0028 (doi:10.3389/fimmu.2024.1472354): the paper's own steps, each fittable on one set of samples.

Layout of X in every stage below: column 0 is the series (batch) code, columns 1.. are the genes. `QuantileNorm`
passes the batch column through, `ComBatStage` consumes it and returns the genes only.

The paper's order, from Methods: "The 'sva' and 'limma' packages in R software were used for data normalization
and batch effect elimination" -> "gene differential expression analysis on the combined datasets of GSE56815 and
GSE56814" -> intersection with the GSE83148 list -> "'glmnet' ... LASSO analysis to further select genes within
both the combined dataset and the GSE83148 dataset, choosing the lambda corresponding to the smallest Binomial
Deviance" -> "The combined dataset was divided into a training set and an internal validation set in an 0.8:0.2
ratio, followed by the construction of an SVM model through ten-fold cross-validation."
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rba4.steps import ComBat, limma_p


class QuantileNorm(BaseEstimator, TransformerMixin):
    """limma::normalizeBetweenArrays(method='quantile'): a reference distribution from the fitting samples.

    A sample outside the fitting set is placed in the same space by mapping its own ranks onto that reference,
    which is the honest out-of-sample extension of quantile normalisation.
    """

    def __init__(self, n_lead=1):
        self.n_lead = n_lead

    def fit(self, X, y=None):
        D = np.asarray(X, float)[:, self.n_lead:]
        self.ref_ = np.sort(D, axis=1).mean(0)
        return self

    def transform(self, X):
        A = np.asarray(X, float); D = A[:, self.n_lead:]
        r = np.argsort(np.argsort(D, axis=1, kind="stable"), axis=1)
        q = np.linspace(0, len(self.ref_) - 1, D.shape[1]) if D.shape[1] != len(self.ref_) else None
        ref = self.ref_ if q is None else np.interp(q, np.arange(len(self.ref_)), self.ref_)
        return np.hstack([A[:, :self.n_lead], ref[r]])


class ComBatStage(BaseEstimator, TransformerMixin):
    """sva::ComBat on the merged matrix; location and scale per series come from the fitting samples only."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        self.cb_ = ComBat(n_cov=0).fit(np.asarray(X, float))
        return self

    def transform(self, X):
        return self.cb_.transform(np.asarray(X, float))


class HRGSelect(BaseEstimator, TransformerMixin):
    """limma P<0.05 on the fitting samples, intersected with the fixed GSE83148 list, then LASSO.

    `external` is the GSE83148 differential list as a boolean mask over the columns: it comes from a different
    cohort (122 CBI patients, 6 controls) and is therefore not refitted in any condition.
    """

    def __init__(self, external=None, alpha=0.05, n_folds=10, Cs=None, random_state=0, min_k=2):
        self.external, self.alpha, self.n_folds, self.Cs, self.random_state, self.min_k = \
            external, alpha, n_folds, Cs, random_state, min_k

    def fit(self, X, y):
        A = np.asarray(X, float); yy = np.asarray(y)
        self.p_ = limma_p(A, yy)
        deg = self.p_ < self.alpha
        self.n_deg_ = int(deg.sum())
        cand = deg & (self.external if self.external is not None else True)
        self.n_common_ = int(cand.sum())
        if cand.sum() < self.min_k:                       # nothing to run LASSO on
            self.mask_ = cand.copy()
            if self.mask_.sum() == 0:
                self.mask_[np.argsort(self.p_)[:self.min_k]] = True
            self.C_ = np.nan; return self
        Xc = A[:, cand]
        mu, sd = Xc.mean(0), Xc.std(0, ddof=1); sd = np.where(sd > 0, sd, 1)
        Zc = (Xc - mu) / sd
        Cs = self.Cs if self.Cs is not None else np.logspace(-2.5, 1.5, 40)
        k = min(self.n_folds, np.bincount(yy.astype(int)).min())
        cv = StratifiedKFold(max(2, int(k)), shuffle=True, random_state=self.random_state)
        g = GridSearchCV(LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=5000),
                         {"C": list(Cs)}, cv=cv, scoring="neg_log_loss", n_jobs=1).fit(Zc, yy)
        coef = g.best_estimator_.coef_.ravel()
        m = np.zeros(A.shape[1], bool); m[np.flatnonzero(cand)[coef != 0]] = True
        if m.sum() < self.min_k:                          # degenerate lambda: fall back to the smallest p-values
            m = np.zeros(A.shape[1], bool)
            m[np.flatnonzero(cand)[np.argsort(self.p_[cand])[:self.min_k]]] = True
        self.mask_, self.C_ = m, float(g.best_params_["C"])
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class CaretSVM(BaseEstimator, ClassifierMixin):
    """caret::train(method='svmRadial'): kernlab scales internally, C chosen by ten-fold CV on the fitting rows.

    caret's default tuning grid for svmRadial with tuneLength=3 is C in {0.25, 0.5, 1} with one estimated sigma;
    sigma is not reported in the paper, so scikit-learn's default gamma='scale' is used and recorded as an
    assumption.
    """

    def __init__(self, random_state=0, n_folds=10, Cs=(0.25, 0.5, 1.0)):
        self.random_state, self.n_folds, self.Cs = random_state, n_folds, Cs

    def fit(self, X, y):
        A = np.asarray(X, float); yy = np.asarray(y)
        self.sc_ = StandardScaler().fit(A)
        k = min(self.n_folds, np.bincount(yy.astype(int)).min())
        cv = StratifiedKFold(max(2, int(k)), shuffle=True, random_state=self.random_state)
        g = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=self.random_state),
                         {"C": list(self.Cs)}, cv=cv, scoring="accuracy", n_jobs=1)
        g.fit(self.sc_.transform(A), yy)
        self.est_, self.best_ = g.best_estimator_, g.best_params_
        self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(self.sc_.transform(np.asarray(X, float)))

    def predict_proba(self, X):
        return self.est_.predict_proba(self.sc_.transform(np.asarray(X, float)))
