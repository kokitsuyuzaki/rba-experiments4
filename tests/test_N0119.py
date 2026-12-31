"""Contract of the custom steps of studies/N0119: the batch recentring, the per-batch standardisation
and the SVD gene ranking. Column 0 of the matrix carries the batch code in all three."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0119")]
from sklearn.linear_model import Ridge                                   # noqa: E402
from rba4 import Pipe, Stage, transform_fold                             # noqa: E402
from pipeline import BatchZ, RemoveBatch, SvdRank                        # noqa: E402


def panel(n=80, p=60, nb=4, seed=0):
    """Gene expression with an additive and multiplicative batch effect and a real signal."""
    g = np.random.default_rng(seed)
    b = np.repeat(np.arange(nb), n // nb).astype(float)
    y = g.normal(25, 6, size=n)
    sig = np.zeros((n, p))
    sig[:, :10] = y[:, None] * g.normal(0.3, 0.05, size=(1, 10))
    D = sig + g.normal(size=(n, p))
    for k in range(nb):
        D[b == k] = D[b == k] * (1 + 0.4 * k) + 3.0 * k                   # batch shift and scale
    return np.column_stack([b, D]), y, b


def test_remove_batch_equalises_the_fitted_rows_batch_means():
    X, y, b = panel()
    Z = RemoveBatch().fit(X).transform(X)
    assert np.allclose(Z[:, 0], X[:, 0]), "the batch column must pass through"
    for k in np.unique(b):
        assert np.allclose(Z[b == k, 1:].mean(0), X[:, 1:].mean(0), atol=1e-9)


def test_remove_batch_uses_only_the_fitted_rows():
    X, y, b = panel()
    tr = np.arange(0, len(X), 2)
    r = RemoveBatch().fit(X[tr])
    assert np.allclose(r.grand_, X[tr, 1:].mean(0))
    for k in np.unique(b):
        assert np.allclose(r.mean_[float(k)], X[tr][b[tr] == k, 1:].mean(0))
    Z = r.transform(X)
    assert not np.allclose(Z[b == 0, 1:].mean(0), Z[:, 1:].mean(0))        # held-out rows are not centred


def test_remove_batch_rejects_an_unseen_batch():
    X, y, b = panel()
    r = RemoveBatch().fit(X[b < 3])
    with pytest.raises(AssertionError):
        r.transform(X[b == 3])


def test_batch_z_standardises_within_each_batch():
    X, y, b = panel()
    Z = BatchZ().fit(X).transform(X)
    for k in np.unique(b):
        assert np.allclose(Z[b == k, 1:].mean(0), 0, atol=1e-9)
        assert np.allclose(Z[b == k, 1:].std(0), 1, atol=1e-9)


def test_batch_z_holds_the_fitted_location_and_scale():
    X, y, b = panel()
    tr = np.arange(0, len(X), 2)
    z = BatchZ().fit(X[tr])
    mu, sd = z.p_[0.0]
    assert np.allclose(mu, X[tr][b[tr] == 0, 1:].mean(0))
    assert np.allclose(sd, X[tr][b[tr] == 0, 1:].std(0))
    out = z.transform(X)[b == 0, 1:]
    assert not np.allclose(out.mean(0), 0, atol=1e-9)
    assert np.allclose(z.transform(X)[tr][b[tr] == 0, 1:].mean(0), 0, atol=1e-9)


def test_batch_z_tolerates_a_constant_gene():
    X, y, b = panel()
    X[:, 5] = 4.0
    Z = BatchZ().fit(X).transform(X)
    assert np.isfinite(Z).all() and np.allclose(Z[:, 5], 0)


def test_svd_rank_keeps_k_genes_and_drops_the_batch_column():
    X, y, b = panel()
    s = SvdRank(k=12).fit(X)
    assert s.get_support().sum() == 12 and len(s.get_support()) == X.shape[1] - 1
    out = s.transform(X)
    assert out.shape == (len(X), 12)
    assert np.allclose(out, X[:, 1:][:, s.get_support()])
    assert SvdRank(k=10_000).fit(X).get_support().all()


def test_svd_rank_ranks_from_the_rows_it_was_fitted_on():
    X, y, b = panel()
    tr = np.arange(0, len(X), 2)
    a = SvdRank(k=12).fit(X[tr]).get_support()
    c = SvdRank(k=12).fit(X).get_support()
    assert not np.array_equal(a, c)
    one = SvdRank(k=12, n_components=3).fit(X[tr])
    assert one.score_.shape == (X.shape[1] - 1,) and np.all(one.score_ >= 0)


def test_svd_rank_finds_the_informative_genes_after_standardisation():
    X, y, b = panel()
    Z = BatchZ().fit(X).transform(X)
    s = SvdRank(k=10).fit(Z)
    assert s.get_support()[:10].sum() >= 7, "the ten signal genes should dominate the leading components"


@pytest.mark.parametrize("leaky", [(), ("batch",), ("zbatch",), ("batch", "zbatch")])
def test_leaky_set_decides_which_rows_the_two_batch_steps_see(leaky):
    X, y, b = panel()
    p = Pipe([Stage("batch", RemoveBatch(), leak="L2"),
              Stage("zbatch", BatchZ(), leak="L2"),
              Stage("rank", SvdRank(k=12), leak="")], Ridge())
    tr = np.flatnonzero(np.arange(len(X)) % 2 == 0)
    te = np.flatnonzero(np.arange(len(X)) % 2 == 1)
    Xtr, ytr, Xte, fitted = transform_fold(p, X, y, tr, te, frozenset(leaky), 0)
    assert Xtr.shape == (len(tr), 12) and Xte.shape == (len(te), 12)
    want = X if "batch" in leaky else X[tr]
    assert np.allclose(dict(fitted)["batch"].grand_, want[:, 1:].mean(0))
    zs = dict(fitted)["zbatch"]
    src = RemoveBatch().fit(want).transform(X if "zbatch" in leaky else X[tr])
    assert np.allclose(zs.p_[0.0][0], src[src[:, 0] == 0, 1:].mean(0))
    # the gene ranking is a training-only step in every condition
    assert np.array_equal(dict(fitted)["rank"].get_support(),
                          SvdRank(k=12).fit(zs.transform(RemoveBatch().fit(want).transform(X[tr])))
                          .get_support())
