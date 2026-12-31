"""studies/N0234: the tumour-versus-normal screen against a fixed normal panel, and the univariate Cox screen.

`test_corrected_fold_ignores_the_held_out_patients` is the leak test. It also covers the thing that makes the
normal panel safe: the 72 solid-tissue-normal samples are not rows of the matrix, carry no survival outcome and
are never evaluated, so the differential-expression step can be fitted inside a fold without a held-out
patient's outcome reaching it.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0234"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import DiffExpress, LassoMultiCox, UniCox, survival_roc_km

PROC = Path("/data/rba4/processed/N0234")


def toy(n=260, p=50, n_norm=40, seed=0):
    """Tumours with a few prognostic genes, and normals that differ from them in a different few."""
    g = np.random.default_rng(seed)
    T = g.normal(5, 1.0, (n, p))
    beta = np.zeros(p)
    beta[:5] = 1.2
    risk = T @ beta
    t = g.exponential(np.exp(-(risk - risk.mean()) / 2) * 900)
    cen = g.exponential(1400, n)
    time = np.minimum(t, cen)
    event = (t <= cen).astype(float)
    N = g.normal(5, 1.0, (n_norm, p))
    N[:, :12] -= 3.0                                   # genes 0-11 are "differentially expressed"
    return T, N, np.column_stack([time, event])


def pipe(N):
    return Pipe([Stage("de", DiffExpress(normal=N, lfc=2.0), leak="L2"),
                 Stage("ucox", UniCox(alpha=0.05), leak="L1")], LassoMultiCox(cv=3))


def test_diffexpress_finds_the_planted_tumour_normal_difference():
    T, N, y = toy()
    d = DiffExpress(normal=N, lfc=2.0).fit(T)
    assert d.mask_[:12].all() and not d.mask_[12:].any()


def test_diffexpress_uses_no_survival_outcome():
    """Its fit signature takes y and must ignore it; that is why it is L2 and not L1."""
    T, N, y = toy()
    a = DiffExpress(normal=N, lfc=2.0).fit(T, y).get_support()
    b = DiffExpress(normal=N, lfc=2.0).fit(T, None).get_support()
    c = DiffExpress(normal=N, lfc=2.0).fit(T, y[::-1]).get_support()
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_unicox_keeps_the_prognostic_genes():
    T, N, y = toy()
    u = UniCox(alpha=0.05).fit(T, y)
    assert u.mask_[:5].sum() >= 4


def test_lasso_multicox_reduces_to_significant_covariates_and_scores_linearly():
    T, N, y = toy()
    Z = UniCox(alpha=0.05).fit(T, y).transform(T)
    m = LassoMultiCox(cv=3).fit(Z, y)
    assert 1 <= len(m.features_) <= len(m.lasso_)
    r = m.predict(Z)
    assert r.shape == (len(y),) and np.ptp(r) > 0
    # the score really is sum(beta_j * standardised expression_j)
    manual = ((Z - m.mu_) / m.sd_)[:, m.features_] @ m.coef_
    assert np.allclose(r, manual)


def test_survival_roc_is_a_proper_auc_and_inverts_with_the_marker():
    T, N, y = toy()
    risk = T[:, :5].sum(1)
    a = survival_roc_km(y[:, 0], y[:, 1], risk, 365.0)
    b = survival_roc_km(y[:, 0], y[:, 1], -risk, 365.0)
    assert 0.5 < a <= 1.0 and abs((a + b) - 1.0) < 0.02


@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"de", "ucox"}), True)])
def test_corrected_fold_ignores_the_held_out_patients(leaky, should_change):
    T, N, y = toy()
    tr, te = splits(y, "holdout_reg", 10, 0, None, 0.5)[0]
    p = pipe(N)
    a = transform_fold(p, T, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(3)
    Tb, yb = T.copy(), y.copy()
    Tb[te] = g.normal(5, 3.0, Tb[te].shape)
    yb[te, 0] = g.exponential(500, len(te))
    yb[te, 1] = 1.0 - yb[te, 1]
    b = transform_fold(p, Tb, yb, tr, te, leaky, seed=0)

    same = a[0].shape == b[0].shape and np.allclose(a[0], b[0])
    sel_a = next(o.get_support() for n, o in a[3] if n == "ucox")
    sel_b = next(o.get_support() for n, o in b[3] if n == "ucox")
    same_sel = sel_a.shape == sel_b.shape and np.array_equal(sel_a, sel_b)
    if should_change:
        assert not (same and same_sel), "condition A must depend on the held-out patients"
    else:
        assert same, "condition B's training matrix must not depend on the held-out patients"
        assert same_sel, "condition B's screened genes must not depend on the held-out patients"


@pytest.mark.skipif(not (PROC / "tumour.pkl").exists(), reason="run studies/N0234/prepare.py first")
def test_deposit_is_the_input_to_the_screen():
    import json

    import pandas as pd
    T = pd.read_pickle(PROC / "tumour.pkl")
    N = pd.read_pickle(PROC / "normal.pkl")
    clin = pd.read_csv(PROC / "clin.tsv", sep="\t")
    chk = json.loads((PROC / "prepare_check.json").read_text())
    # the matrix must hold every basement-membrane gene, not the 33 the paper's screen kept
    assert T.shape[1] == 222 and list(T.columns) == list(N.columns)
    assert len(N) == 72 == chk["published_n_normal"]
    assert len(clin) == len(T) and (clin.time > 0).all()
    assert all(chk["signature_genes_present"].values()), "all eight published signature genes must be present"
