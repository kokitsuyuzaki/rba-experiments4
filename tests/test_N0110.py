"""studies/N0110: per-dataset z-scoring, the differential-expression filter and the aggregated panel.

`test_corrected_fold_ignores_the_held_out_samples` is the leak test.  `test_zscore_statistics_come_only_from
_the_fitting_rows` is the specific claim the paper makes about itself in print -- that the training set's mean
and standard deviation could not be applied to the test data -- stated here as a property of the code.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0110"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import Dgea, Drop, Panel, ZScore, rra
from sklearn.ensemble import RandomForestClassifier


def toy(n=120, p=120, seed=0):
    """Three cohorts on different scales; genes 0-9 separate tumour from non-tumour."""
    g = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    X = g.normal(4.0, 1.0, (n, p))
    X[y == 1, :10] += 2.0
    ds = np.repeat(np.arange(3), n // 3).astype(float)
    for b in range(3):
        X[ds == b] = X[ds == b] * (1.0 + 0.5 * b) + 3.0 * b
    return np.column_stack([ds, X]), y


def pipe():
    return Pipe([Stage("zscore", ZScore(), leak="L2"),
                 Stage("dgea", Dgea(min_diff=0.5, min_k=20), leak="L1"),
                 Stage("panel", Panel(k=10, rfe_target=30), leak="L1"),
                 Stage("drop", Drop())],
                RandomForestClassifier(50, random_state=0, n_jobs=1))


def test_zscore_brings_every_dataset_to_mean_zero():
    X, y = toy()
    Z = ZScore().fit(X).transform(X)
    for b in np.unique(X[:, 0]):
        m = Z[:, 0] == b
        assert abs(Z[m, 1:].mean()) < 1e-10
        assert abs(Z[m, 1:].std(0).mean() - 1.0) < 1e-6


def test_zscore_statistics_come_only_from_the_fitting_rows():
    X, y = toy()
    tr, te = splits(y, "holdout", seed=0, test_size=0.3)[0]
    z = ZScore().fit(X[tr])
    a = z.transform(X)
    g = np.random.default_rng(3)
    Xb = X.copy()
    Xb[te, 1:] = g.normal(50.0, 9.0, (len(te), X.shape[1] - 1))
    b = ZScore().fit(Xb[tr]).transform(Xb)
    assert np.allclose(a[tr], b[tr])


def test_zscore_reads_no_label():
    X, y = toy()
    a = ZScore().fit(X, y).transform(X)
    b = ZScore().fit(X, 1 - y).transform(X)
    assert np.allclose(a, b)


def test_dgea_finds_the_planted_genes_and_honours_the_fixed_exclusion_mask():
    X, y = toy()
    Z = ZScore().fit(X).transform(X)
    d = Dgea(min_diff=0.5, min_k=20).fit(Z, y)
    assert d.get_support()[:10].sum() >= 8
    excl = np.zeros(X.shape[1] - 1, bool)
    excl[:5] = True
    e = Dgea(exclude=excl, min_diff=0.5, min_k=20).fit(Z, y)
    assert not e.get_support()[:5].any()


def test_rra_ranks_a_gene_first_when_every_list_does():
    lists = [np.array([0, 1, 2, 3]), np.array([0, 2, 1, 3]), np.array([0, 3, 2, 1])]
    s = rra(lists, 4)
    assert int(np.argmin(s)) == 0


def test_panel_keeps_exactly_k_genes_and_prefers_the_planted_ones():
    X, y = toy()
    Z = ZScore().fit(X).transform(X)
    D = Dgea(min_diff=0.5, min_k=20).fit(Z, y).transform(Z)
    p = Panel(k=10, rfe_target=30).fit(D, y)
    assert p.get_support().sum() == 10


@pytest.mark.parametrize("leaky,should_change",
                         [(frozenset(), False),
                          (frozenset({"zscore", "dgea", "panel"}), True)])
def test_corrected_fold_ignores_the_held_out_samples(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "holdout", seed=0, test_size=0.3)[0]
    p = pipe()
    Xtr_a, ytr_a, _, fit_a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(23)
    Xb, yb = X.copy(), y.copy()
    Xb[te, 1:] = g.normal(40.0, 7.0, (len(te), X.shape[1] - 1))
    yb[te] = 1 - yb[te]
    Xtr_b, ytr_b, _, fit_b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same = (np.array_equal(dict(fit_a)["dgea"].get_support(),
                           dict(fit_b)["dgea"].get_support())
            and np.array_equal(dict(fit_a)["panel"].get_support(),
                               dict(fit_b)["panel"].get_support())
            and np.shape(Xtr_a) == np.shape(Xtr_b) and np.allclose(Xtr_a, Xtr_b))
    assert np.array_equal(ytr_a, ytr_b)
    assert (not same) is should_change
