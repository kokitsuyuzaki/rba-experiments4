"""P0503 steps: the released notebook's median imputation and RFE-XGBoost, as fittable rba4 stages."""
import hashlib
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import XGBRegressor

# the hyperparameters the paper reports for "the final tuned XGBoost model" (Methods, Feature selection with
# RFE-XGBoost): learning rate 0.03, max_depth 5, n_estimators 700, subsample 0.7, colsample_bytree 0.9,
# min_child_weight 3, gamma 0, reg_alpha 0.1, reg_lambda 3.
BEST = dict(n_estimators=700, max_depth=5, learning_rate=0.03, subsample=0.7, colsample_bytree=0.9,
            min_child_weight=3, gamma=0, reg_alpha=0.1, reg_lambda=3)

# the notebook's RandomizedSearchCV search space (cell 5)
SPACE = {"n_estimators": [300, 500, 700, 900], "max_depth": [3, 4, 5, 6, 7],
         "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2], "subsample": [0.5, 0.7, 0.85, 1.0],
         "colsample_bytree": [0.7, 0.8, 0.9, 1.0], "min_child_weight": [1, 3, 5, 7, 10],
         "gamma": [0, 1, 2, 3, 5], "reg_alpha": [0, 0.1, 0.5, 1.0], "reg_lambda": [1, 3, 5, 10]}


def xgb(params=None, random_state=42, n_jobs=1):
    return XGBRegressor(**(params or BEST), objective="reg:squarederror",
                        random_state=random_state, n_jobs=n_jobs, tree_method="hist")


class Median(BaseEstimator, TransformerMixin):
    """`X.replace([inf,-inf],nan).fillna(X.median())` of the notebook, fitted on whichever rows it is given."""
    def __init__(self): pass
    def fit(self, X, y=None):
        Z = np.asarray(X, float).copy(); Z[~np.isfinite(Z)] = np.nan
        self.med_ = np.nanmedian(Z, axis=0); self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
        self.n_filled_ = int((~np.isfinite(np.asarray(X, float))).sum()); return self
    def transform(self, X):
        Z = np.asarray(X, float).copy(); bad = ~np.isfinite(Z)
        Z[bad] = np.take(self.med_, np.nonzero(bad)[1]) if bad.any() else Z[bad]
        return Z


_CACHE = {}

class RFEXGB(BaseEstimator, TransformerMixin):
    """`rfe_xgb()` of the released notebook: fit XGBoost, drop the 10% of features with the lowest gain
    importance, repeat until `target_n` remain. Deterministic given the rows, so results are memoised."""
    def __init__(self, params=None, target_n=15, drop_frac=0.10, random_state=42, n_jobs=1):
        self.params, self.target_n, self.drop_frac = params, target_n, drop_frac
        self.random_state, self.n_jobs = random_state, n_jobs

    def _key(self, X, y):
        h = hashlib.blake2b(np.ascontiguousarray(X, float).view(np.uint8), digest_size=16)
        h.update(np.ascontiguousarray(y, float).view(np.uint8))
        h.update(repr((sorted((self.params or BEST).items()), self.target_n, self.drop_frac,
                       self.random_state)).encode())
        return h.hexdigest()

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        k = self._key(X, y)
        if k in _CACHE:
            self.mask_, self.n_fits_ = _CACHE[k], 0; return self
        feats = list(range(X.shape[1])); n = 0
        while len(feats) > self.target_n:
            m = xgb(self.params, self.random_state, self.n_jobs).fit(X[:, feats], y); n += 1
            imp = pd.Series(m.feature_importances_, index=feats).sort_values()
            drop_n = max(1, int(len(feats) * self.drop_frac))
            drop = set(imp.index[:drop_n].tolist())
            feats = [f for f in feats if f not in drop]
        self.mask_ = np.zeros(X.shape[1], bool); self.mask_[feats] = True; self.n_fits_ = n
        _CACHE[k] = self.mask_
        return self

    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]


class XGBCfg(BaseEstimator):
    """XGBRegressor whose whole hyperparameter vector is one settable parameter, so that rba4's grid search
    explores a fixed list of candidate configurations (the paper's randomized search budget)."""
    _estimator_type = "regressor"
    def __init__(self, cfg=None, random_state=42, n_jobs=1):
        self.cfg, self.random_state, self.n_jobs = cfg, random_state, n_jobs
    def fit(self, X, y):
        self.m_ = xgb(self.cfg, self.random_state, self.n_jobs).fit(np.asarray(X, float), np.asarray(y, float))
        return self
    def predict(self, X): return self.m_.predict(np.asarray(X, float))


def sample_space(n, seed=42):
    """`n` configurations drawn from the notebook's search space the way RandomizedSearchCV draws them."""
    r = np.random.RandomState(seed); keys = sorted(SPACE)
    out, seen = [], set()
    while len(out) < n:
        c = {k: SPACE[k][r.randint(len(SPACE[k]))] for k in keys}
        t = tuple(sorted(c.items()))
        if t in seen: continue
        seen.add(t); out.append({k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                                 for k, v in c.items()})
    return out
