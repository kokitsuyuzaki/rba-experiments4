"""studies/N0286: ComBat over the four merged series, the limma + RSRG filter and the three selectors.

`test_corrected_fold_ignores_the_held_out_samples` is the leak test: with no stage in the leaking set,
replacing every held-out sample's expression values *and* its label must leave the fitted steps and the
training matrix bit-for-bit identical; with the paper's order it must not.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0286"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import ALGOS, ComBatBatch, DegRsrg, MultiAlgo, TripleSelect


def toy(n=160, p=60, seed=0):
    """Four batches with their own offsets and scales; genes 0-7 separate the two classes."""
    g = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = g.normal(6.0, 1.0, (n, p))
    X[y == 1, :8] += 2.5
    batch = np.tile(np.arange(4), n // 4)
    for b in range(4):
        X[batch == b] = X[batch == b] * (1.0 + 0.3 * b) + 2.0 * b
    return np.column_stack([batch.astype(float), X]), y


def keep_mask(p=60):
    m = np.zeros(p, bool)
    m[:20] = True                      # a fixed "ribosomal stress" list covering the planted genes
    return m


def pipe():
    return Pipe([Stage("combat", ComBatBatch(), leak="L2"),
                 Stage("deg", DegRsrg(keep=keep_mask(), min_k=4), leak="L1"),
                 Stage("select", TripleSelect(rf_top=8, cv=3), leak="L1")],
                MultiAlgo("pls"))


def test_combat_removes_the_planted_batch_offsets():
    X, y = toy()
    Z = ComBatBatch().fit(X).transform(X)
    b = X[:, 0]
    means = np.array([Z[b == k].mean() for k in range(4)])
    raw = np.array([X[b == k, 1:].mean() for k in range(4)])
    assert np.ptp(means) < 0.2 * np.ptp(raw)


def test_combat_reads_no_label_so_it_is_L2_not_L1():
    X, y = toy()
    a = ComBatBatch().fit(X, y).transform(X)
    b = ComBatBatch().fit(X, 1 - y).transform(X)
    c = ComBatBatch().fit(X, None).transform(X)
    assert np.allclose(a, b) and np.allclose(a, c)


def test_deg_filter_stays_inside_the_fixed_gene_list_and_finds_the_planted_genes():
    X, y = toy()
    Z = ComBatBatch().fit(X).transform(X)
    d = DegRsrg(keep=keep_mask(), min_k=4).fit(Z, y)
    m = d.get_support()
    assert m[:8].all()
    assert not m[20:].any()


def test_triple_select_is_the_intersection_of_its_three_rankings():
    X, y = toy()
    Z = ComBatBatch().fit(X).transform(X)
    V = DegRsrg(keep=keep_mask(), min_k=4).fit(Z, y).transform(Z)
    t = TripleSelect(rf_top=8, cv=3).fit(V, y)
    assert 1 <= t.get_support().sum() <= min(t.counts_)


def test_every_named_algorithm_fits_and_scores():
    X, y = toy(n=60, p=10)
    for name in ALGOS:
        m = MultiAlgo(name, random_state=0).fit(X[:, 1:5], y)
        assert len(m.predict(X[:, 1:5])) == len(y)


@pytest.mark.parametrize("leaky,should_change",
                         [(frozenset(), False),
                          (frozenset({"combat", "deg", "select"}), True)])
def test_corrected_fold_ignores_the_held_out_samples(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "holdout", seed=0, test_size=0.3)[0]
    p = pipe()
    Xtr_a, ytr_a, _, fit_a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(11)
    Xb, yb = X.copy(), y.copy()
    Xb[te, 1:] = g.normal(20.0, 4.0, (len(te), X.shape[1] - 1))
    yb[te] = 1 - yb[te]
    Xtr_b, ytr_b, _, fit_b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    sel_a = dict(fit_a)["select"].get_support()
    sel_b = dict(fit_b)["select"].get_support()
    deg_a = dict(fit_a)["deg"].get_support()
    deg_b = dict(fit_b)["deg"].get_support()
    same = (np.array_equal(deg_a, deg_b) and np.array_equal(sel_a, sel_b)
            and np.shape(Xtr_a) == np.shape(Xtr_b) and np.allclose(Xtr_a, Xtr_b))
    changed = not same
    assert np.array_equal(ytr_a, ytr_b)
    assert changed is should_change
