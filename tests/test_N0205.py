"""studies/N0205: the univariate Cox screen over every mRNA and the cuproptosis co-expression filter.

Two things are pinned here. `test_cox_univariate_agrees_with_lifelines` checks the vectorised Efron solver the
screen depends on against lifelines.CoxPHFitter, because a wrong p-value would silently change which genes the
screen keeps in every condition. `test_corrected_fold_ignores_the_held_out_patients` is the leak test: with no
stage in the leaking set, replacing the held-out patients' expression and survival by noise must leave the
training matrix and the screened gene set bit-identical, and with the stages in the leaking set it must not.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0205"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import CoxLassoCV, CuproptosisCoexp, UniCox, cox_univariate, survival_roc_km

PROC = Path("/data/rba4/processed/N0205")
N_REF = 19


def toy(n=300, p=60, n_ref=N_REF, seed=0):
    """Survival with a handful of prognostic genes, plus a reference block correlated with some of them."""
    g = np.random.default_rng(seed)
    n_ref = min(n_ref, p)
    A = g.normal(5, 1.0, (n, p))
    beta = np.zeros(p)
    beta[:6] = 1.2
    risk = A @ beta
    t = g.exponential(np.exp(-(risk - risk.mean()) / 2) * 800)
    cen = g.exponential(1200, n)
    time = np.minimum(t, cen)
    event = (t <= cen).astype(float)
    R = A[:, :n_ref] * 0.9 + g.normal(0, 0.4, (n, n_ref))          # reference block tracks the first n_ref genes
    X = np.hstack([A, R])
    return X, np.column_stack([time, event])


def pipe():
    return Pipe([Stage("ucox", UniCox(alpha=0.05, n_ref=N_REF), leak="L1"),
                 Stage("coexp", CuproptosisCoexp(n_ref=N_REF), leak="L2")], CoxLassoCV(cv=3))


def test_cox_univariate_agrees_with_lifelines():
    import pandas as pd
    from lifelines import CoxPHFitter
    X, y = toy(n=150, p=25, n_ref=8)
    A = X[:, :10]
    _, _, p, hr = cox_univariate(A, y[:, 0], y[:, 1])
    for j in range(10):
        d = pd.DataFrame({"g": A[:, j], "T": y[:, 0], "E": y[:, 1]})
        f = CoxPHFitter().fit(d, "T", "E")
        assert abs(hr[j] - float(f.summary.loc["g", "exp(coef)"])) < 1e-4, j
        assert abs(p[j] - float(f.summary.loc["g", "p"])) < 1e-4, j


def test_unicox_keeps_the_prognostic_genes_and_passes_the_reference_block_through():
    X, y = toy()
    u = UniCox(alpha=0.05, n_ref=N_REF).fit(X, y)
    assert u.mask_[:6].sum() >= 5
    Z = u.transform(X)
    assert Z.shape[1] == u.mask_.sum() + N_REF
    assert np.allclose(Z[:, -N_REF:], X[:, -N_REF:]), "the reference block must pass through unchanged"


def test_coexp_keeps_only_genes_correlated_with_the_reference_block():
    X, y = toy()
    c = CuproptosisCoexp(n_ref=N_REF).fit(X)
    kept = np.flatnonzero(c.mask_)
    assert set(kept) and set(kept) <= set(range(N_REF)), "only the genes the reference block tracks may survive"
    assert c.transform(X).shape == (len(y), c.mask_.sum())


def test_survival_roc_is_a_proper_auc_and_inverts_with_the_marker():
    X, y = toy()
    risk = X[:, :6].sum(1)
    a = survival_roc_km(y[:, 0], y[:, 1], risk, 365.0)
    b = survival_roc_km(y[:, 0], y[:, 1], -risk, 365.0)
    assert 0.5 < a <= 1.0 and abs((a + b) - 1.0) < 0.02


@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"ucox", "coexp"}), True)])
def test_corrected_fold_ignores_the_held_out_patients(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "holdout_reg", 10, 0, None, 1.0 / 3.0)[0]
    p = pipe()
    a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(7)
    Xb, yb = X.copy(), y.copy()
    Xb[te] = g.normal(5, 3.0, Xb[te].shape)
    yb[te, 0] = g.exponential(400, len(te))
    yb[te, 1] = 1.0 - yb[te, 1]
    b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same = a[0].shape == b[0].shape and np.allclose(a[0], b[0])
    sel_a = next(o.get_support() for n, o in a[3] if n == "ucox")
    sel_b = next(o.get_support() for n, o in b[3] if n == "ucox")
    same_sel = np.array_equal(sel_a, sel_b)
    if should_change:
        assert not (same and same_sel), "condition A must depend on the held-out patients"
    else:
        assert same, "condition B's training matrix must not depend on the held-out patients"
        assert same_sel, "condition B's screened genes must not depend on the held-out patients"


@pytest.mark.skipif(not (PROC / "expr.pkl").exists(), reason="run studies/N0205/prepare.py first")
def test_deposit_is_the_input_to_the_screen():
    import json

    import pandas as pd
    L = pd.read_pickle(PROC / "expr.pkl")
    clin = pd.read_csv(PROC / "clin.tsv", sep="\t")
    chk = json.loads((PROC / "prepare_check.json").read_text())
    # the matrix must hold every mRNA, not a pre-selected subset, or selection leakage cannot be tested
    assert L.shape[1] > 15000 and abs(L.shape[1] - chk["published_n_mrna"]) < 500
    assert len(clin) == L.shape[0] and (clin.time > 0).all()
    assert chk["cuproptosis"]["present"] == 19
    assert list(L.index) == list(clin["sample"])
