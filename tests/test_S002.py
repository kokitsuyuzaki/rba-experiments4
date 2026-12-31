"""Contract of the custom steps of studies/S002 (site-aware ComBat, the no-harmonisation reference, the
per-seed cohort builder) and of the Table 7 / Table 8 arithmetic that studies/S001 rests on.

The study modules are loaded by explicit path under unique names: several studies in this repository ship a
module called `pipeline`, and importing them all through sys.path would hand every test the first one that
happened to be imported.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rba4 import Pipe, Stage, oof, splits, transform_fold          # noqa: E402
from rba4.steps import ComBat                                      # noqa: E402
from sklearn.preprocessing import MinMaxScaler                     # noqa: E402
from sklearn.svm import LinearSVC                                  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S002 = load("s002_pipeline", "studies/S002/pipeline.py")
S001 = load("s001_structure_check", "studies/S001/structure_check.py")


def toy(n=240, p=12, sites=4, seed=0):
    """Two classes over several sites, each site with its own additive shift and multiplicative scale.
    Row layout is the one rba4.steps.ComBat expects: [site, sex, age, features...]."""
    g = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    b = np.repeat(np.arange(sites), n // sites)
    X = g.normal(size=(n, p))
    X[:, :3] += y[:, None] * 1.5                       # class signal
    X = X * (1 + b[:, None]) + b[:, None] * 5.0        # site scale and shift
    sex = g.integers(0, 2, n).astype(float)
    age = g.normal(40, 10, n)
    return np.column_stack([b.astype(float), sex, age, X]), y, b


# ---------------------------------------------------------------- ComBatSite


def test_combatsite_removes_the_site_shift_and_drops_the_covariate_columns():
    X, y, b = toy()
    Z = S002.ComBatSite().fit(X).transform(X)
    assert Z.shape == (X.shape[0], X.shape[1] - 3)
    raw = np.array([X[b == s, 3:].mean(0) for s in np.unique(b)])
    adj = np.array([Z[b == s].mean(0) for s in np.unique(b)])
    assert adj.std(0).max() < raw.std(0).max() / 10


def test_combatsite_agrees_with_rba4_combat_when_every_batch_was_seen():
    X, _, _ = toy()
    a = S002.ComBatSite().fit(X).transform(X)
    c = ComBat(n_cov=2).fit(X).transform(X)
    assert np.allclose(a, c)


def test_combatsite_leaves_an_unseen_site_unadjusted_instead_of_raising():
    X, y, b = toy()
    seen = b < 3
    m = S002.ComBatSite().fit(X[seen])
    Z = m.transform(X)                                  # site 3 was never fitted
    assert m.n_unseen_ == int((~seen).sum())
    # a row of an unseen site is only standardised by the grand mean and pooled sd, i.e. returned unchanged
    assert np.allclose(Z[~seen], X[~seen, 3:])
    assert not np.allclose(Z[seen], X[seen, 3:])


def test_combatsite_fitted_on_a_subset_still_maps_held_out_rows_of_the_same_sites():
    X, y, b = toy()
    tr = np.arange(0, len(y), 2)
    m = S002.ComBatSite().fit(X[tr])
    Z = m.transform(X)
    assert m.n_unseen_ == 0
    adj = np.array([Z[b == s].mean(0) for s in np.unique(b)])
    assert adj.std(0).max() < np.array([X[b == s, 3:].mean(0) for s in np.unique(b)]).std(0).max() / 10


def test_passthrough_drops_the_same_columns_and_changes_nothing_else():
    X, _, _ = toy()
    Z = S002.Passthrough().fit(X).transform(X)
    assert np.array_equal(Z, X[:, 3:])


# ---------------------------------------------------------------- cohort()


def frame(n=300, p=5, seed=0):
    g = np.random.default_rng(seed)
    d = pd.DataFrame({"Site": g.integers(1, 4, n), "SDx": g.choice([0, 3, 4], n, p=[0.6, 0.25, 0.15]),
                      "Age": g.normal(40, 10, n), "Sex": g.integers(1, 3, n)})
    for j in range(p):
        d[f"f{j}"] = g.normal(size=n)
    return d


def test_cohort_balances_the_classes_and_keeps_only_the_requested_labels():
    d = frame()
    X, y, idx, site = S002.cohort(d, (3, 4), (0,), seed=0)
    assert set(y) == {0, 1}
    assert (y == 0).sum() == (y == 1).sum()
    assert (y == 1).sum() == int(d.SDx.isin([3, 4]).sum())        # the minority class is kept whole
    assert set(d.loc[idx, "SDx"]) <= {0, 3, 4}
    assert np.array_equal(y, d.loc[idx, "SDx"].isin([3, 4]).astype(int).to_numpy())


def test_cohort_layout_is_site_sex_age_then_features():
    d = frame()
    X, y, idx, site = S002.cohort(d, (3, 4), (0,), seed=1)
    assert X.shape[1] == 3 + (len(d.columns) - 4)
    assert np.array_equal(X[:, 0], d.loc[idx, "Site"].to_numpy(float))
    assert np.array_equal(X[:, 1], d.loc[idx, "Sex"].to_numpy(float))
    assert np.array_equal(X[:, 2], d.loc[idx, "Age"].to_numpy(float))
    assert np.array_equal(X[:, 3:], d.loc[idx].iloc[:, 4:].to_numpy(float))
    assert np.array_equal(site, d.loc[idx, "Site"].to_numpy(int))


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_cohort_is_reproducible_for_a_seed_and_moves_between_seeds(seed):
    d = frame()
    a = S002.cohort(d, (3, 4), (0,), seed=seed)[2]
    assert np.array_equal(a, S002.cohort(d, (3, 4), (0,), seed=seed)[2])
    assert not np.array_equal(a, S002.cohort(d, (3, 4), (0,), seed=seed + 100)[2])


# ---------------------------------------------------------------- A versus B


def test_combat_is_fitted_on_everyone_in_A_and_on_the_training_rows_only_in_B():
    X, y, _ = toy()
    p = Pipe([Stage("combat", S002.ComBatSite(), leak="L2"), Stage("scale", MinMaxScaler(), leak="L2")],
             LinearSVC(dual=True, max_iter=5000))
    tr, te = splits(y, "holdout", seed=0, test_size=0.2)[0]
    fits = {}
    for cond, leaky in (("A", ("combat",)), ("B", ())):
        _, _, _, fitted = transform_fold(p, X, y, tr, te, frozenset(leaky), seed=0)
        fits[cond] = dict(fitted)["combat"]
    # the grand mean of condition A uses the held-out rows, so it differs from the training-only one
    assert not np.allclose(fits["A"].alpha_, fits["B"].alpha_)
    # and A's parameters are exactly those of a fit on every row
    assert np.allclose(fits["A"].alpha_, S002.ComBatSite().fit(X).alpha_)
    assert np.allclose(fits["B"].alpha_, S002.ComBatSite().fit(X[tr]).alpha_)


def test_both_conditions_score_the_same_rows():
    X, y, _ = toy()
    p = Pipe([Stage("combat", S002.ComBatSite(), leak="L2"), Stage("scale", MinMaxScaler(), leak="L2")],
             LinearSVC(dual=True, max_iter=5000))
    folds = splits(y, "holdout", seed=3, test_size=0.2)
    a = oof(p, X, y, folds, ("combat",), seed=3, nested=False)
    b = oof(p, X, y, folds, (), seed=3, nested=False)
    assert np.array_equal(a["index"], b["index"]) and np.array_equal(a["y"], b["y"])


# ---------------------------------------------------------------- S001's published tables


def test_the_two_published_confusion_matrices_reproduce_their_captions():
    eight = S001.summarise("t8", S001.TABLE8, 0.375)
    seven = S001.summarise("t7", S001.TABLE7, 0.35)
    assert eight["n_samples"] == seven["n_samples"] == 144
    assert eight["error_rate_matches_caption"] and seven["error_rate_matches_caption"]
    assert eight["row_sums_match_table_2"] and seven["row_sums_match_table_2"]


def test_the_tensor_pipeline_never_confuses_the_tissue_but_the_random_forest_does():
    eight = S001.summarise("t8", S001.TABLE8, 0.375)
    seven = S001.summarise("t7", S001.TABLE7, 0.35)
    assert eight["tissue_errors"] == 0
    assert seven["tissue_errors"] > 30
    # Table 8 is unchanged by swapping tumour for normal in both indices; Table 7 is not
    assert eight["invariant_under_swapping_the_two_tissues"]
    assert eight["cells_differing_under_that_swap"] == 0
    assert not seven["invariant_under_swapping_the_two_tissues"]
    # all of the tensor pipeline's errors are in the measurement-group direction
    assert eight["measurement_group_errors"] == eight["n_samples"] - eight["correct"]


def test_the_two_level_tissue_mode_puts_the_label_in_the_features_sign():
    rows = S001.tissue_mode_sign(shape=(600, 24, 2, 3), trials=4, seed=11)
    assert all(r["tissue_entries_have_opposite_sign"] for r in rows)
    assert all(r["group_vector_single_signed"] and r["replicate_vector_single_signed"] for r in rows)
    assert all(r["feature_sign_separates_tissue"] for r in rows)
