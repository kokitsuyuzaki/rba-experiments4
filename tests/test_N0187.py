"""studies/N0187: the differential-expression screen and the LASSO feature selection.

`test_corrected_fold_ignores_the_held_out_rows` is the leak test: with no stage in the leaking set, replacing
the held-out rows by noise must leave the training matrix and the selected gene set bit-identical; with the
stages in the leaking set it must not. `LassoSelect` standardises as part of its fit, so this also pins the
mean and the standard deviation to the fitted rows.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0187"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import DEScreen, FixedKeep, LassoSelect, logistic

PROC = Path("/data/rba4/processed/N0187")


def toy(n=48, p=129, k=12, seed=0):
    """Two groups with k genes carrying a real difference and the rest pure noise."""
    g = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n - n // 2)].astype(int)
    X = g.normal(6, 1.0, (n, p))
    X[:, :k] += np.outer(y, g.normal(1.5, 0.3, k))
    return X, y


def pipe():
    return Pipe([Stage("de", DEScreen(alpha=0.05), leak="L1"),
                 Stage("lasso", LassoSelect(cv=5), leak="L1")], logistic())


def test_de_screen_finds_the_planted_genes_and_few_others():
    X, y = toy()
    d = DEScreen(alpha=0.05).fit(X, y)
    assert d.mask_[:12].all()
    assert d.mask_[12:].sum() < 0.15 * (X.shape[1] - 12)


def test_de_screen_never_returns_an_empty_set():
    """A fold in which nothing reaches P < 0.05 must still hand the LASSO something to work with."""
    g = np.random.default_rng(1)
    X = g.normal(0, 1, (10, 40))
    y = np.r_[np.ones(5), np.zeros(5)].astype(int)
    d = DEScreen(alpha=1e-12, min_k=2).fit(X, y)
    assert d.fallback_ and d.mask_.sum() == 2


def test_lasso_select_standardises_on_its_own_rows_only():
    X, y = toy()
    s = LassoSelect(cv=5).fit(X[:30], y[:30])
    assert np.allclose(s.mu_, X[:30].mean(0)) and np.allclose(s.sd_, X[:30].std(0))
    assert 1 <= s.mask_.sum() <= X.shape[1]
    assert s.transform(X).shape == (len(y), s.mask_.sum())


def test_fixedkeep_is_fixed():
    X, y = toy()
    m = np.zeros(X.shape[1], bool)
    m[[1, 5, 7]] = True
    a = FixedKeep(mask=m).fit(X[:20], y[:20]).get_support()
    b = FixedKeep(mask=m).fit(X[20:], y[20:]).get_support()
    assert np.array_equal(a, b) and a.sum() == 3


@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"de", "lasso"}), True)])
def test_corrected_fold_ignores_the_held_out_rows(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "holdout", 10, 0, None, 0.3)[0]
    p = pipe()
    a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(99)
    Xb, yb = X.copy(), y.copy()
    Xb[te] = g.normal(6, 3.0, Xb[te].shape)
    yb[te] = 1 - yb[te]
    b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same = a[0].shape == b[0].shape and np.allclose(a[0], b[0]) and np.array_equal(a[1], b[1])
    sel_a = next(o.get_support() for n, o in a[3] if n == "lasso")
    sel_b = next(o.get_support() for n, o in b[3] if n == "lasso")
    same_sel = sel_a.shape == sel_b.shape and np.array_equal(sel_a, sel_b)
    if should_change:
        assert not (same and same_sel), "condition A must depend on the held-out rows"
    else:
        assert same, "condition B's training matrix must not depend on the held-out rows"
        assert same_sel, "condition B's selected features must not depend on the held-out rows"


@pytest.mark.skipif(not (PROC / "expr.pkl").exists(), reason="run studies/N0187/prepare.py first")
def test_deposit_matches_the_paper_and_the_authors_own_gene_lists():
    import pandas as pd
    X = pd.read_pickle(PROC / "expr.pkl")
    S = pd.read_csv(PROC / "samples.tsv", sep="\t")
    gs = pd.read_csv(PROC / "ad_gene_set.tsv", sep="\t")
    # GEO holds 21 AD lesional samples; the paper reports 20 and does not say which it dropped
    assert len(S) == 48 and int(S.y.sum()) == 21 and int((S.y == 0).sum()) == 27
    assert int((S.groupby("patient").size() == 2).sum()) == 21
    assert len(gs) == 134 and int(gs.candidate_fig7a.sum()) == 29 and int(gs.lasso_selected.sum()) == 14
    assert X.shape == (48, int(gs.in_matrix.sum()))
    # every gene the paper names as a candidate or a LASSO feature exists in the reconstructed matrix
    assert set(gs.gene[gs.candidate_fig7a]) <= set(X.columns)
    assert set(gs.gene[gs.lasso_selected]) <= set(X.columns)
