"""P1365 (doi:10.1186/s13321-025-01066-5): the fitted steps of the PKSmart human PK pipeline.

Released code, `01_Predict_human_data_Morgan_Mordred.ipynb` cells 6, 11, 14 (the selection) and
`03_Predict_human_data_with_artificial_animal_data_mfp_mrd.ipynb` cell 22 (the standardisation and the
nested cross-validation), in order:

    Mordred_table = Mordred_table.dropna(axis='columns')
    selected_Features = fs_variance(Mordred_table.iloc[:,:-1], threshold=0.05)          # all 1283 compounds
    new_Mordred_table = Mordred_table[selected_Features]
    data_cor_df, pairwise_df = get_pairwise_correlation(population_df=new_Mordred_table)
    variable_cor_sum = data_cor_df.abs().sum().sort_values().index
    pairwise_df = pairwise_df.query("correlation > 0.95")
    excluded = pairwise_df.apply(lambda x: determine_high_cor_pair(x, variable_cor_sum), axis="columns")
    new_Mordred_table = new_Mordred_table.drop(list(set(excluded.tolist())), axis=1)
    selected_Features = fs_variance(Morganfingerprint_table.iloc[:,:-1], threshold=0.05) # all 1283 compounds
    ...
    X = df[features] ; Y = df[endpoint]
    scaler = StandardScaler() ; X = scaler.fit_transform(X)          # <- all rows of this endpoint's subset
    for i in range(42, 47):
        outercv = KFold(n_splits=5, random_state=i, shuffle=True)

`Select` below is that selection as one fittable step and `Scale` is `StandardScaler` with sklearn's own
imputation-free behaviour; the nine predicted-animal-PK columns sit at the end of the matrix, are not part of
the selection (the notebook appends them to the selected list) and are standardised with everything else.
"""
import hashlib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

# The selection does not depend on the model's hyperparameters, but the inner grid search refits every stage
# for each of the 108 configurations. This memoises the mask on the exact bytes of the fitting block, so the
# result is identical and the 108 repeats cost one fit. Per-process, and bounded.
_CACHE = {}
_CACHE_MAX = 64

MORDRED_THRESHOLD = 0.05
MORGAN_THRESHOLD = 0.05
CORR_CUTOFF = 0.95


def _variance_keep(X, threshold):
    """sklearn VarianceThreshold: keep columns with variance strictly greater than the threshold."""
    return np.nanvar(np.asarray(X, float), axis=0) > threshold


def _corr_prune(X, keep, cutoff=CORR_CUTOFF):
    """`get_pairwise_correlation` + `determine_high_cor_pair` of the released notebook, vectorised.

    Of every pair of columns with Pearson correlation greater than `cutoff` (signed, as the released
    `query("correlation > 0.95")` is), drop the one with the larger sum of absolute correlations to all
    columns -- `variable_cor_sum` orders ascending, and `determine_high_cor_pair` returns the member with
    the *higher* position in that order.
    """
    Z = np.asarray(X, float)[:, keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(Z, rowvar=False)
    C = np.atleast_2d(C)
    order = np.argsort(np.abs(np.nan_to_num(C, nan=0.0)).sum(0), kind="stable")
    rank = np.empty(C.shape[0], int); rank[order] = np.arange(C.shape[0])
    i, j = np.tril_indices(C.shape[0], -1)                 # pandas .where(tril(k=-1)).stack(): pair_a = row i
    hit = np.nan_to_num(C[i, j], nan=-1.0) > cutoff
    drop_local = np.unique(np.where(rank[i[hit]] > rank[j[hit]], i[hit], j[hit]))
    out = keep.copy()
    out[np.flatnonzero(keep)[drop_local]] = False
    return out


def select_features(M, F, m_names, f_names):
    """The released selection applied to a Mordred block M and a Morgan block F; returns the kept names."""
    mk = _corr_prune(M, _variance_keep(M, MORDRED_THRESHOLD))
    fk = _variance_keep(F, MORGAN_THRESHOLD)
    return list(m_names[mk]) + list(f_names[fk])


class Select(BaseEstimator, TransformerMixin):
    """Variance threshold + pairwise-correlation pruning on the Mordred block, variance threshold on the
    Morgan block, the trailing `n_pass` columns (the predicted animal PK) passed through untouched.

    Columns are laid out as [ Mordred (n_mordred) | Morgan | passthrough (n_pass) ]."""

    def __init__(self, n_mordred, n_pass=9, mordred_threshold=MORDRED_THRESHOLD,
                 morgan_threshold=MORGAN_THRESHOLD, corr_cutoff=CORR_CUTOFF, min_k=2):
        self.n_mordred, self.n_pass = n_mordred, n_pass
        self.mordred_threshold, self.morgan_threshold, self.corr_cutoff = mordred_threshold, morgan_threshold, corr_cutoff
        self.min_k = min_k

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        key = (hashlib.sha1(np.ascontiguousarray(X).view(np.uint8)).hexdigest(), X.shape, self.n_mordred,
               self.n_pass, self.mordred_threshold, self.morgan_threshold, self.corr_cutoff, self.min_k)
        if key in _CACHE:
            self.mask_ = _CACHE[key]
            return self
        p = X.shape[1]; a, b = self.n_mordred, p - self.n_pass
        m = np.zeros(p, bool)
        m[:a] = _corr_prune(X[:, :a], _variance_keep(X[:, :a], self.mordred_threshold), self.corr_cutoff)
        m[a:b] = _variance_keep(X[:, a:b], self.morgan_threshold)
        m[b:] = True
        if m[:b].sum() < self.min_k:                                 # never hand the model only the 9 columns
            v = np.nanvar(X[:, :b], axis=0); m[np.argsort(-v)[: self.min_k]] = True
        self.mask_ = m
        if len(_CACHE) >= _CACHE_MAX: _CACHE.clear()
        _CACHE[key] = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class Scale(BaseEstimator, TransformerMixin):
    """StandardScaler (mean removal, unit variance) as one named stage."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        self.s_ = StandardScaler().fit(np.asarray(X, float))
        return self

    def transform(self, X):
        return self.s_.transform(np.asarray(X, float))
