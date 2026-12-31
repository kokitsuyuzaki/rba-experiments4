"""studies/N0209 adds three steps of its own.

The audit's whole claim is that only ComBat's fit scope differs between the conditions, so the two steps that
follow it must behave identically in A and in B: Pick is a fixed column list that is never fitted, and
Standardise must use the fitting rows' mean and standard deviation, which is what the paper says it did
("We standardized the test set based on the mean and the standard deviation of the train set").
"""
import importlib.util
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rba4.steps import ComBat

_spec = importlib.util.spec_from_file_location("n0209_run", ROOT / "studies" / "N0209" / "run.py")
n0209 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(n0209)
ComBatKeep, Pick, Standardise = n0209.ComBatKeep, n0209.Pick, n0209.Standardise


def toy(seed=0, nb=3, per=30, p=12):
    g = np.random.default_rng(seed)
    b = np.repeat(np.arange(nb), per).astype(float)
    y = np.tile([0, 1], len(b) // 2)
    X = g.normal(0, 1, (len(b), p)) + np.outer(y, g.normal(0, 1, p))
    for k in range(nb):
        X[b == k] = X[b == k] * (1 + 0.5 * k) + 2.0 * k
    return np.hstack([b[:, None], X]), y, b


def test_combatkeep_passes_the_batch_code_through_and_matches_plain_combat():
    X, y, b = toy()
    k = ComBatKeep().fit(X, y).transform(X)
    assert np.array_equal(k[:, 0], X[:, 0])
    assert np.allclose(k[:, 1:], ComBat().fit(X, y).transform(X))


def test_pick_drops_the_batch_code_and_keeps_the_named_columns():
    X, y, b = toy()
    cols = [0, 3, 7]
    P = Pick(cols=cols).fit(X, y).transform(X)
    assert P.shape == (X.shape[0], 3)
    assert np.allclose(P, X[:, 1:][:, cols])


def test_pick_is_not_fitted_so_it_cannot_differ_between_conditions():
    X, y, b = toy()
    tr = np.arange(0, len(y), 2)
    a = Pick(cols=[1, 2]).fit(X[tr], y[tr]).transform(X)
    c = Pick(cols=[1, 2]).fit(X, y).transform(X)
    assert np.allclose(a, c)


def test_standardise_uses_the_fitting_rows_only():
    g = np.random.default_rng(1)
    A = g.normal(0, 1, (60, 5))
    B = g.normal(5, 3, (40, 5))                 # held-out rows with a quite different location and scale
    s = Standardise().fit(A)
    assert np.allclose(s.mu_, A.mean(0)) and np.allclose(s.sd_, A.std(0, ddof=1))
    Z = s.transform(B)
    assert np.allclose(Z, (B - A.mean(0)) / A.std(0, ddof=1))
    assert not np.allclose(Z.mean(0), 0, atol=0.2), "the held-out rows must not be centred on their own mean"
    assert np.allclose(s.transform(A).mean(0), 0, atol=1e-12)


def test_standardise_survives_a_constant_column():
    X = np.ones((20, 3)); X[:, 1] = np.arange(20)
    Z = Standardise().fit(X).transform(X)
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, 0], 0)


def test_the_published_feature_set_is_on_disk_and_parses():
    f = ROOT / "studies" / "N0209" / "table_s1_gene_sets.tsv"
    import pandas as pd
    t = pd.read_csv(f, sep="\t")
    assert list(t.columns) == ["gene_symbol", "gene_set"]
    want = set(t.loc[t.gene_set.isin(n0209.GENE_SETS), "gene_symbol"])
    assert len(want) == 211, "the IFN + TNF induced genes + Mito Large Ribo union of Table S1"
