"""Contract of the custom steps of studies/P1365 (PKSmart's unsupervised selection and standardisation)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from sklearn.ensemble import RandomForestRegressor                        # noqa: E402
from sklearn.feature_selection import VarianceThreshold                   # noqa: E402
from sklearn.preprocessing import StandardScaler                          # noqa: E402
from rba4 import Pipe, Stage, splits, transform_fold                      # noqa: E402

# every study folder has its own pipeline.py, so load this one under a name of its own
import importlib.util                                                     # noqa: E402
_spec = importlib.util.spec_from_file_location("p1365_pipeline", ROOT / "studies/P1365/pipeline.py")
pipeline = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pipeline)
Select, Scale = pipeline.Select, pipeline.Scale
select_features, _corr_prune, _variance_keep = pipeline.select_features, pipeline._corr_prune, pipeline._variance_keep


def released_pruning(df, cutoff=0.95):
    """`get_pairwise_correlation` + `determine_high_cor_pair` of the released notebook, verbatim in pandas."""
    data_cor_df = df.corr(method="pearson")
    natri = data_cor_df.where(np.tril(np.ones(data_cor_df.shape), k=-1).astype(bool))
    pairwise = natri.stack().reset_index()
    pairwise.columns = ["pair_a", "pair_b", "correlation"]
    order = data_cor_df.abs().sum().sort_values().index

    def high(row):
        return row["pair_a"] if order.get_loc(row["pair_a"]) > order.get_loc(row["pair_b"]) else row["pair_b"]

    pairwise = pairwise.query(f"correlation > {cutoff}")
    if not len(pairwise):
        return []
    return sorted(set(pairwise.apply(high, axis="columns").tolist()))


def descriptors(n=80, p=25, seed=0):
    """Continuous columns with planted redundancy and some near-constant ones."""
    g = np.random.default_rng(seed)
    base = g.normal(size=(n, p))
    base[:, 1] = base[:, 0] + 0.02 * g.normal(size=n)        # correlated > 0.95 with column 0
    base[:, 2] = -base[:, 0] + 0.02 * g.normal(size=n)       # anti-correlated: must NOT be pruned
    base[:, 3] = 0.01 * g.normal(size=n)                     # variance far below 0.05
    return pd.DataFrame(base, columns=[f"d{i}" for i in range(p)])


def test_corr_prune_matches_the_released_pandas_implementation():
    for seed in range(4):
        df = descriptors(seed=seed)
        keep = _variance_keep(df.values, 0.05)
        kept = df.columns[keep]
        mine = set(kept[_corr_prune(df.values, keep)[keep]])
        theirs = set(kept) - set(released_pruning(df[kept]))
        assert mine == theirs, (seed, sorted(mine ^ theirs))


def test_negative_correlation_is_not_pruned_as_the_released_query_does_not():
    df = descriptors(seed=7)
    keep = _variance_keep(df.values, 0.05)
    out = _corr_prune(df.values, keep)
    assert out[2], "column 2 correlates -1 with column 0 and the released code only prunes correlation > 0.95"
    assert not (out[0] and out[1]), "one of the two nearly identical columns must go"


def test_variance_keep_is_sklearns_variance_threshold():
    df = descriptors(seed=1)
    assert np.array_equal(_variance_keep(df.values, 0.05),
                          VarianceThreshold(0.05).fit(df.values).get_support())


def test_select_handles_the_three_blocks_and_passes_the_animal_columns_through():
    g = np.random.default_rng(2)
    M = descriptors(n=90, p=20, seed=2).values
    F = (g.random((90, 30)) < np.linspace(0.001, 0.5, 30)).astype(float)   # Morgan-like, some near-constant
    A = g.normal(size=(90, 9))                                             # predicted animal PK
    X = np.hstack([M, F, A])
    s = Select(n_mordred=20, n_pass=9).fit(X)
    m = s.get_support()
    assert m[-9:].all(), "the nine predicted animal PK columns are never selected away"
    assert not m[:20].all(), "the near-constant and the redundant Mordred columns must be dropped"
    assert m[20:50].sum() < 30, "Morgan bits below the variance threshold must be dropped"
    assert np.array_equal(s.transform(X), X[:, m])
    # the Morgan block gets only the variance filter, never the correlation pruning
    assert np.array_equal(m[20:50], _variance_keep(F, 0.05))


def test_select_features_agrees_with_the_stage():
    M = descriptors(n=70, p=18, seed=3)
    g = np.random.default_rng(3)
    F = pd.DataFrame((g.random((70, 12)) < np.linspace(0.01, 0.5, 12)).astype(float),
                     columns=[f"Mfp{i}" for i in range(12)])
    names = select_features(M.values, F.values, M.columns.to_numpy(), F.columns.to_numpy())
    X = np.hstack([M.values, F.values, np.zeros((70, 1))])
    m = Select(n_mordred=18, n_pass=1).fit(X).get_support()
    assert list(np.concatenate([M.columns.to_numpy(), F.columns.to_numpy()])[m[:-1]]) == names


def test_select_cache_returns_the_same_mask_as_a_cold_fit():
    g = np.random.default_rng(5)
    X = np.hstack([descriptors(n=60, p=15, seed=5).values, g.random((60, 10)).round(), g.normal(size=(60, 9))])
    pipeline._CACHE.clear()
    cold = Select(15, 9).fit(X).get_support().copy()
    assert len(pipeline._CACHE) == 1
    warm = Select(15, 9).fit(X).get_support()
    assert np.array_equal(cold, warm)
    pipeline._CACHE.clear()
    assert np.array_equal(cold, Select(15, 9).fit(X).get_support())
    # a different fitting block must not hit the cache
    cold2 = Select(15, 9).fit(X[:40]).get_support()
    assert len(pipeline._CACHE) == 2 and len(cold2) == X.shape[1]


def test_scale_is_standardscaler():
    g = np.random.default_rng(4)
    X = g.normal(3, 7, (50, 6))
    assert np.allclose(Scale().fit(X).transform(X), StandardScaler().fit(X).transform(X))


def test_leaky_stages_see_held_out_rows_and_corrected_ones_do_not():
    g = np.random.default_rng(6)
    M = descriptors(n=100, p=20, seed=6).values
    F = (g.random((100, 20)) < np.linspace(0.01, 0.5, 20)).astype(float)
    A = g.normal(size=(100, 9))
    X = np.hstack([M, F, A]); y = g.normal(size=100)
    pipe = Pipe([Stage("select", Select(20, 9), leak="L2"), Stage("scale", Scale(), leak="L2")],
                RandomForestRegressor(n_estimators=10, random_state=0))
    tr, te = splits(y, "kfold", 5, 0)[0]

    _, _, _, leaked = transform_fold(pipe, X, y, tr, te, leaky={"select", "scale"}, seed=0)
    _, _, _, clean = transform_fold(pipe, X, y, tr, te, leaky=set(), seed=0)
    assert np.array_equal(dict(leaked)["select"].get_support(), Select(20, 9).fit(X).get_support())
    assert np.array_equal(dict(clean)["select"].get_support(), Select(20, 9).fit(X[tr]).get_support())
    # the standardisation's centre comes from all rows in A and from the training rows in B
    mask_l = dict(leaked)["select"].get_support(); mask_c = dict(clean)["select"].get_support()
    assert np.allclose(dict(leaked)["scale"].s_.mean_, X[:, mask_l].mean(0))
    assert np.allclose(dict(clean)["scale"].s_.mean_, X[tr][:, mask_c].mean(0))


@pytest.mark.parametrize("leaky", [set(), {"select"}, {"scale"}, {"select", "scale"}])
def test_every_condition_scores_the_same_held_out_rows(leaky):
    g = np.random.default_rng(8)
    X = np.hstack([descriptors(n=80, p=16, seed=8).values, g.random((80, 16)).round(), g.normal(size=(80, 9))])
    y = g.normal(size=80)
    pipe = Pipe([Stage("select", Select(16, 9), leak="L2"), Stage("scale", Scale(), leak="L2")],
                RandomForestRegressor(n_estimators=10, random_state=0))
    tr, te = splits(y, "kfold", 4, 2)[0]
    Xtr, ytr, Xte, _ = transform_fold(pipe, X, y, tr, te, leaky=leaky, seed=2)
    assert len(Xte) == len(te) and len(Xtr) == len(tr) == len(ytr)
