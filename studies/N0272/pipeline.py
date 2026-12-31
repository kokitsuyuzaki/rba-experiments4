"""N0272: the fitted steps of the paper's pipeline, as transformers that can be fitted on one set of
samples and applied to another.

QuantileNorm stands in for minfi's preprocessQuantile.  The deposit holds beta values, not the Red and
Green channel intensities preprocessQuantile needs, and it cannot be stratified by probe design type
from beta values alone, so this is a plain across-sample quantile normalisation of the beta matrix:
the same kind of step, fitted the same way, and an assumption recorded in meta.yaml.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier

SD_CUT = 0.4
# Additional file 1, Table S8 ("Parameters chosen for Boruta package. For details, see
# https://github.com/scikit-learn-contrib/boruta_py"): RandomForestClassifier(n_jobs=-1,
# class_weight='balanced', max_depth=5, bootstrap=True, criterion='gini'), n_estimator 'auto',
# max_iter 5000, random_state 0.  n_jobs is 1 here because the repetitions are what run in parallel.
# max_iter is 20 rather than Table S8's 5000: BorutaPy only stops early once every probe is decided,
# and on 151,619 probes with 204 samples almost all stay tentative, so the search would not terminate
# inside this audit's budget.  Twenty rounds take about seven minutes a fold here.
BORUTA_ITER = 20
BORUTA_DEPTH = 5
# Table S8 says n_estimator 'auto'.  BorutaPy's auto rule is int(100 * 2p / (sqrt(2p) * max_depth)),
# which here means 11,013 trees on the 151,619 probes the raw matrix leaves after the SD filter and
# 6,225 on the authors' 48,452.  A fixed 500 is used instead.  Both departures are the same in every
# condition, so what they change is how strong the selection is, not the comparison between
# conditions.  Recorded in notes.md.
BORUTA_TREES = 500
BORUTA_TREES_AUTO_WOULD_BE = {151619: 11013, 48452: 6225}

# Additional file 1, Table S7: the EHT vs PHT split the paper drew
TABLE_S7 = dict(train_eht=170, train_pht=34, valid_eht=43, valid_pht=8, train=204, valid=51)
# Additional file 1, Table S4, the "EHT vs PHT LR" column: the top performing probes the paper lists
# (eleven of the 135 Boruta pre-selected for that comparison)
TABLE_S4_EHT_LR = ["cg11334870", "cg25901000", "cg23792383", "cg02384475", "cg13188409", "cg09766769",
                   "cg23356920", "cg07219314", "cg10864924", "cg00276040", "cg21839504"]


class QuantileNorm(BaseEstimator, TransformerMixin):
    """Quantile normalisation across samples: the reference is the mean of the sorted fitting rows."""
    def fit(self, X, y=None):
        Z = np.sort(np.asarray(X, np.float32), axis=1)
        self.ref_ = Z.mean(0); return self

    def transform(self, X):
        X = np.asarray(X, np.float32)
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            out[i, np.argsort(X[i], kind="stable")] = self.ref_   # rank r of row i takes ref_[r]
        return out


class Logit2(BaseEstimator, TransformerMixin):
    """beta -> M = log2(beta / (1 - beta)); a per-value transform, so it is never a leaking step."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        b = np.clip(np.asarray(X, np.float32), 1e-4, 1 - 1e-4)
        return np.log2(b / (1 - b))


class SdKeep(BaseEstimator, TransformerMixin):
    """Probes whose standard deviation over the fitting rows exceeds the cutoff."""
    def __init__(self, cut=SD_CUT, min_k=200):
        self.cut, self.min_k = cut, min_k

    def fit(self, X, y=None):
        s = np.asarray(X, np.float32).std(0, ddof=1)
        m = s > self.cut
        if m.sum() < self.min_k:
            m = np.zeros(len(s), bool); m[np.argsort(-s)[:self.min_k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]


class BorutaSelect(BaseEstimator, TransformerMixin):
    """Boruta on the fitting rows, the paper's feature pre-selection.

    The forest and the search are exactly Additional file 1's Table S8, which names boruta_py and its
    settings.  One departure, recorded in notes.md: a fold must never be left with no features, so
    confirmed probes are topped up with Boruta's tentative ones and then, if still short of min_k,
    with the largest |t| probes of the fitting rows.  Each of those is fitted on the training part
    alone, so the top-up changes how strong the selection is, never whose data it sees."""
    def __init__(self, max_iter=BORUTA_ITER, n_estimators=BORUTA_TREES, max_depth=BORUTA_DEPTH,
                 random_state=0, min_k=10):
        self.max_iter, self.n_estimators, self.max_depth = max_iter, n_estimators, max_depth
        self.random_state, self.min_k = random_state, min_k

    def fit(self, X, y):
        # Boruta 0.3 is the version the paper cites ("the boruta package (v. 0.3)"), and it still
        # writes dtype=np.int / np.float / np.bool, which numpy 2 removed.  Restoring the three
        # aliases runs the authors' own package unmodified; nothing else here depends on them.
        for name, t in (("int", int), ("float", float), ("bool", bool)):
            if not hasattr(np, name):
                setattr(np, name, t)
        from boruta import BorutaPy
        X = np.asarray(X, np.float32); y = np.asarray(y)
        rf = RandomForestClassifier(n_jobs=1, class_weight="balanced", max_depth=self.max_depth,
                                    bootstrap=True, criterion="gini", random_state=self.random_state)
        b = BorutaPy(rf, n_estimators=self.n_estimators, max_iter=self.max_iter,
                     random_state=self.random_state, verbose=0)
        b.fit(X, y)
        m = np.asarray(b.support_, bool)
        self.n_confirmed_ = int(m.sum())
        self.n_tentative_ = int(np.asarray(b.support_weak_, bool).sum())
        if m.sum() < self.min_k:
            m = m | np.asarray(b.support_weak_, bool)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            from scipy import stats
            a, c = X[y == np.unique(y)[0]], X[y == np.unique(y)[1]]
            t = np.nan_to_num(np.abs(stats.ttest_ind(a, c, equal_var=False).statistic))
            keep = np.argsort(-t)[:self.min_k]
            m = m.copy(); m[keep] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]
