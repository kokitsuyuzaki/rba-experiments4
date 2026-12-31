"""P0085 (doi:10.3390/diagnostics16203413): the released LUAD driver-mutation pipeline as fittable stages.

Order of operations, taken from `geo_data_preparation.py` and `luad_mutation_classifier.py` of
https://github.com/SibelKervanci/nsclc-driver-mutation-classification :

  median imputation (per gene)            geo_data_preparation.main:  expr_combined.fillna(expr_combined.median())
  ComBat over the 16,156 genes            geo_data_preparation.main:  neuroCombat(dat=expr_combined.T, covars=batch)
  top-2000 genes by inter-sample variance geo_data_preparation.select_top_genes
  ComBat over the 2,000 genes             luad_mutation_classifier section 3
  SHAP selection of 500 genes             luad_mutation_classifier section 5
  StandardScaler, per outer fold          luad_mutation_classifier section 8
  SMOTE, per outer fold                   luad_mutation_classifier section 8
  five base learners + voting             luad_mutation_classifier sections 4, 8

The first five steps all ran once, on the pooled cohort (the first four) or on the training partition of
outer fold 1 (the fifth), before/across the five-fold split that produced the reported numbers. They are
the stages carrying a `leak` label. Scaling and SMOTE were already done inside each fold and keep
`leak=""`, so they are fitted on the training rows in every condition.

The matrix flowing through the stages is [batch code, gene_1 ... gene_p]; `DropBatch` removes the batch
column after the second ComBat.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, matthews_corrcoef
from imblearn.over_sampling import SMOTE

from rba4.steps import ComBat

RANDOM_STATE = 42          # the released script fixes every seed at 42
SMOTE_K = 5
INNER_FOLDS = 3
PARETO_TRIALS = 200

# luad_mutation_classifier.py, BEST_PARAMS (output of bayesian.py, a 50-trial Optuna TPE search on the
# training partition of outer fold 1, transferred into the script by hand)
BEST_PARAMS = {
    "XGB": dict(n_estimators=553, max_depth=9, learning_rate=0.02115, subsample=0.5027,
                colsample_bytree=0.7786, min_child_weight=7, gamma=1.0318, reg_alpha=0.01009,
                reg_lambda=0.05167),
    "LGBM": dict(n_estimators=194, max_depth=11, learning_rate=0.14309, num_leaves=159,
                 subsample=0.78510, colsample_bytree=0.46286, min_child_samples=21,
                 reg_alpha=0.00013, reg_lambda=0.44987),
    "RF": dict(n_estimators=500, max_depth=13, min_samples_split=13, min_samples_leaf=5,
               max_features=0.3),
    "CatBoost": dict(iterations=455, depth=6, learning_rate=0.13735, l2_leaf_reg=1.64820,
                     border_count=183, bagging_temperature=0.98639),
}
# SVM is tuned inside the pipeline by a 50-trial Optuna run on outer fold 1's training partition
# (Section 2.6.3); the result is printed in Table 4 and is used here, as the script uses BEST_PARAMS, so
# that A and B share one model and one search budget. studies/P0085/tune_svm.py reruns that search from
# the data and independently recovers the kernel and gamma and C = 1.262 against the published 1.541.
SVM_PARAMS = dict(C=1.541, kernel="rbf", gamma="auto")    # Table 4, "SVM | Bayesian (TPE)"


def build_model(name, n_jobs=1, params=None, random_state=RANDOM_STATE):
    p = dict(params or BEST_PARAMS[name])
    if name == "XGB":
        from xgboost import XGBClassifier
        p.update(eval_metric="mlogloss", random_state=random_state, tree_method="hist",
                 device="cpu", n_jobs=n_jobs)
        return XGBClassifier(**p)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        p.update(class_weight="balanced", random_state=random_state, verbose=-1, device="cpu",
                 n_jobs=n_jobs)
        return LGBMClassifier(**p)
    if name == "RF":
        p.update(class_weight="balanced", random_state=random_state, n_jobs=n_jobs)
        return RandomForestClassifier(**p)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        p.update(auto_class_weights="Balanced", random_seed=random_state, verbose=0,
                 task_type="CPU", thread_count=n_jobs)
        return CatBoostClassifier(**p)
    if name == "SVM":
        return SVC(probability=True, class_weight="balanced", random_state=random_state, **p)
    raise ValueError(name)


# --------------------------------------------------------------------------------------- stages
class Impute(BaseEstimator, TransformerMixin):
    """Per-gene median of the fitting rows; column 0 (the batch code) is passed through."""

    def fit(self, X, y=None):
        self.med_ = np.nanmedian(np.asarray(X, float)[:, 1:], axis=0)
        self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
        return self

    def transform(self, X):
        Z = np.asarray(X, float).copy()
        i, j = np.where(~np.isfinite(Z[:, 1:]))
        Z[i, j + 1] = self.med_[j]
        return Z


class ComBatKeep(BaseEstimator, TransformerMixin):
    """Parametric ComBat on columns 1:, with the batch code in column 0 kept in place."""

    def __init__(self, tol=1e-4):
        self.tol = tol

    def fit(self, X, y=None):
        self.cb_ = ComBat(n_cov=0, tol=self.tol).fit(np.asarray(X, float))
        return self

    def transform(self, X):
        Z = np.asarray(X, float)
        return np.column_stack([Z[:, 0], self.cb_.transform(Z)])


class VarTop(BaseEstimator, TransformerMixin):
    """The k genes with the highest inter-sample variance over the fitting rows (pandas var, ddof=1)."""

    def __init__(self, k=2000):
        self.k = k

    def fit(self, X, y=None):
        v = np.asarray(X, float)[:, 1:].var(axis=0, ddof=1)
        self.idx_ = np.sort(np.argsort(-v, kind="stable")[: self.k])
        self.mask_ = np.zeros(np.asarray(X).shape[1] - 1, bool)
        self.mask_[self.idx_] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        Z = np.asarray(X, float)
        return np.column_stack([Z[:, 0], Z[:, 1:][:, self.idx_]])


class DropBatch(BaseEstimator, TransformerMixin):
    """Remove the batch column. Learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, 1:]


class FixedGenes(BaseEstimator, TransformerMixin):
    """A gene set chosen once elsewhere and reused unchanged, as the paper reuses the SHAP set of outer
    fold 1's training partition for folds 2-5. Learns nothing, so it is never refitted inside a fold."""

    def __init__(self, idx=(), n_features=None):
        self.idx, self.n_features = idx, n_features

    def fit(self, X, y=None):
        return self

    def get_support(self):
        m = np.zeros(self.n_features, bool)
        m[np.asarray(self.idx, int)] = True
        return m

    def transform(self, X):
        return np.asarray(X, float)[:, np.asarray(self.idx, int)]


class ShapSelect(BaseEstimator, TransformerMixin):
    """Section 2.5: a Random Forest (200 trees, depth 10, balanced) fitted on the scaled and SMOTE-balanced
    fitting rows; mean |SHAP| over samples and classes from TreeExplainer on the first 300 scaled fitting
    rows; the k genes with the largest value, kept in that order as the released code does."""

    def __init__(self, k=500, n_explain=300, random_state=RANDOM_STATE, n_jobs=1):
        self.k, self.n_explain, self.random_state, self.n_jobs = k, n_explain, random_state, n_jobs

    def fit(self, X, y):
        import shap
        X = np.asarray(X, float)
        y = np.asarray(y)
        Xs = StandardScaler().fit_transform(X)
        Xr, yr = SMOTE(random_state=self.random_state, k_neighbors=SMOTE_K).fit_resample(Xs, y)
        rf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced",
                                    random_state=self.random_state, n_jobs=self.n_jobs).fit(Xr, yr)
        v = shap.TreeExplainer(rf).shap_values(Xs[: self.n_explain])
        a = np.asarray(v) if not isinstance(v, list) else np.stack([np.asarray(s) for s in v])
        if a.ndim == 3:                       # (samples, features, classes) or (classes, samples, features)
            axes = (0, 2) if a.shape[1] == X.shape[1] else (0, 1)
            imp = np.abs(a).mean(axis=axes)
        else:
            imp = np.abs(a).mean(axis=0)
        self.importance_ = np.asarray(imp, float).ravel()
        self.idx_ = np.argsort(self.importance_)[::-1][: self.k]
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[self.idx_] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.idx_]


# --------------------------------------------------------------------------- the voting ensembles
def _weighted(w, probs):
    keys = ["XGB", "LGBM", "RF", "CatBoost", "SVM"]
    tot = sum(w[k] for k in keys)
    return sum(w[k] * probs[k] for k in keys) / tot


class HeteroEnsemble(BaseEstimator, ClassifierMixin):
    """Section 2.6.4/2.6.5. mode='soft': the equally weighted average of the five base learners'
    probabilities. mode='pareto': the weights are chosen by NSGA-II (200 trials, objectives mean macro-F1
    and mean MCC over an inner 3-fold cross-validation of the training rows), the point of the Pareto front
    with the largest F1 + MCC being taken.

    The released code refits the five base learners inside every NSGA-II trial, although neither the data,
    the hyperparameters nor the seeds change between trials; the inner-fold probabilities are therefore
    identical in all 200 trials and are computed once here, which leaves the selected weights unchanged.
    """

    def __init__(self, mode="pareto", random_state=RANDOM_STATE, n_trials=PARETO_TRIALS,
                 inner_folds=INNER_FOLDS, n_jobs=1, svm_params=None):
        self.mode, self.random_state, self.n_trials = mode, random_state, n_trials
        self.inner_folds, self.n_jobs, self.svm_params = inner_folds, n_jobs, svm_params

    def _base(self):
        return {n: build_model(n, n_jobs=self.n_jobs, random_state=self.random_state,
                               params=self.svm_params if n == "SVM" else None)
                for n in ["XGB", "LGBM", "RF", "CatBoost", "SVM"]}

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = {n: m.fit(X, y) for n, m in self._base().items()}
        self.w_ = {n: 1.0 for n in self.models_}
        if self.mode == "pareto":
            self.w_ = self._pareto(X, y)
        return self

    def _pareto(self, X, y):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.random_state)
        cached = []
        for tr, va in cv.split(X, y):
            probs = {n: clone(m).fit(X[tr], y[tr]).predict_proba(X[va]) for n, m in self._base().items()}
            cached.append((probs, y[va]))

        def objective(t):
            w = {"XGB": t.suggest_float("w_xgb", 0.1, 5.0), "LGBM": t.suggest_float("w_lgbm", 0.1, 5.0),
                 "RF": t.suggest_float("w_rf", 0.1, 3.0), "CatBoost": t.suggest_float("w_cat", 0.1, 5.0),
                 "SVM": t.suggest_float("w_svm", 0.1, 5.0)}
            f1s, mccs = [], []
            for probs, yv in cached:
                pred = np.argmax(_weighted(w, probs), axis=1)
                f1s.append(f1_score(yv, pred, average="macro", zero_division=0))
                mccs.append(matthews_corrcoef(yv, pred))
            return float(np.mean(f1s)), float(np.mean(mccs))

        study = optuna.create_study(directions=["maximize", "maximize"],
                                    sampler=optuna.samplers.NSGAIISampler(seed=self.random_state))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        best = max(study.best_trials, key=lambda t: t.values[0] + t.values[1]).params
        self.inner_objective_ = (float(max(t.values[0] + t.values[1] for t in study.best_trials)),)
        return {"XGB": best["w_xgb"], "LGBM": best["w_lgbm"], "RF": best["w_rf"],
                "CatBoost": best["w_cat"], "SVM": best["w_svm"]}

    def predict_proba(self, X):
        X = np.asarray(X, float)
        return _weighted(self.w_, {n: m.predict_proba(X) for n, m in self.models_.items()})

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def f1_macro_scorer(y, score):
    """Macro F1 from a class-probability matrix; the objective the paper optimises and reports."""
    s = np.asarray(score, float)
    pred = np.unique(y)[np.argmax(s, axis=1)] if s.ndim == 2 else (s > 0.5).astype(int)
    return float(f1_score(y, pred, average="macro", zero_division=0))
