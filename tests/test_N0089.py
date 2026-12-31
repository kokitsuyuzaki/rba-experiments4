"""Contract of the custom steps of studies/N0089: the cohort-wide low-expression filter, the fold-wise
variance ranking and scaling, and the co-expression plus STRING graph."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0089")]
from rba4 import Pipe, Stage, transform_fold                               # noqa: E402
from pipeline import Log2, LowExpression, TopVariance, ZScore, build_graph  # noqa: E402

N, P = 40, 60


def table(seed=0):
    g = np.random.default_rng(seed)
    X = g.lognormal(0, 1.2, (N, P))
    X[:, :10] *= 0.01                     # a block that no sample expresses
    return X, np.array([f"G{i}" for i in range(P)])


def test_low_expression_keeps_a_gene_expressed_above_one_in_a_fifth_of_the_rows():
    X, _ = table()
    f = LowExpression(1.0, 0.2).fit(X)
    assert np.array_equal(f.get_support(), (X > 1.0).mean(0) >= 0.2)
    assert f.transform(X).shape == (N, int(f.get_support().sum()))


def test_low_expression_sees_only_the_rows_it_is_fitted_on():
    X, _ = table()
    tr = np.arange(N - 8)
    a = LowExpression(1.0, 0.2).fit(X[tr])
    Y = X.copy()
    Y[tr[-1]:, :] = 100.0                 # lift everything outside the fit
    b = LowExpression(1.0, 0.2).fit(Y[tr])
    assert np.array_equal(a.get_support(), b.get_support())


def test_top_variance_keeps_exactly_k_genes_by_variance_of_the_fitted_rows():
    X, _ = table()
    t = TopVariance(12).fit(np.log2(X + 1))
    v = np.log2(X + 1).var(0)
    assert int(t.get_support().sum()) == 12
    assert set(np.flatnonzero(t.get_support())) == set(np.argsort(-v, kind="stable")[:12])


def test_zscore_uses_the_training_mean_and_deviation():
    X, _ = table()
    tr, te = np.arange(30), np.arange(30, N)
    z = ZScore().fit(X[tr])
    out = z.transform(X[te])
    assert np.allclose(out, (X[te] - X[tr].mean(0)) / X[tr].std(0, ddof=1))
    assert abs(z.transform(X[tr]).mean()) < 1e-8


def test_graph_is_symmetric_and_mixes_coexpression_with_string():
    X, genes = table()
    Z = np.log2(X + 1)
    pairs = [(genes[0], genes[1], 0.9), (genes[2], genes[3], 0.5)]
    ei, ew = build_graph(Z, genes, pairs, coexpr_cut=0.6)
    assert ei.shape[0] == 2 and len(ew) == ei.shape[1]
    have = {(int(a), int(b)) for a, b in zip(*ei)}
    assert all((b, a) in have for a, b in have), "every edge must appear in both directions"
    assert (0, 1) in have and (2, 3) in have, "the STRING pairs must be present"
    assert ew.max() <= 1.0 + 1e-9 and ew.min() > 0


def test_graph_is_built_from_the_training_rows_only():
    X, genes = table()
    Z = np.log2(X + 1)
    tr = np.arange(30)
    a = build_graph(Z[tr], genes, [], 0.6)
    Y = Z.copy()
    Y[30:] = 0.0
    b = build_graph(Y[tr], genes, [], 0.6)
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])


@pytest.mark.parametrize("leaky", [(), ("filter",)])
def test_the_leaky_set_decides_which_rows_the_filter_sees(leaky):
    X, genes = table()
    y = np.tile([0, 1], N // 2)
    p = Pipe([Stage("filter", LowExpression(1.0, 0.2), leak="L2"),
              Stage("log2", Log2(), leak=""),
              Stage("top", TopVariance(12), leak=""),
              Stage("zscore", ZScore(), leak="")], est=None)
    tr, te = np.arange(30), np.arange(30, N)
    Y = X.copy()
    Y[te, :5] = 50.0                      # genes only the held-out rows express
    Xtr, ytr, Xte, fitted = transform_fold(p, Y, y, tr, te, frozenset(leaky), 0)
    kept = dict(fitted)["filter"].get_support()
    assert kept[:5].all() == ("filter" in leaky), (
        "a gene that only the held-out rows express may survive the filter only when it is leaky")
    assert Xtr.shape[1] == Xte.shape[1] == 12
