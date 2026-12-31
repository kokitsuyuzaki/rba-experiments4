"""studies/N0252 adds one fitted step of its own: ComBat with a context block and a rule for a batch
that the fitting rows never contained.  Everything in this paper's audit turns on that rule, so it is
pinned here, together with the check that identifies the authors' pre-ComBat table: applying the
library's ComBat to it reproduces their own normalised file.
"""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0252"))

from rba4.steps import ComBat
from pipeline import ComBatCtx, CorrSelect, ENet

PRE = Path("/data/rba4/src/N0252/x/covid_19_analysis-master/data/old/QTof-B1-8_pHILIC_HSS_pos-neg_forMPP.csv")
PROC = Path("/data/rba4/processed/N0252")


def toy(seed=0, nb=4, per=25, p=40):
    """Four batches with a real class signal and a batch-specific location and scale shift."""
    g = np.random.default_rng(seed)
    b = np.repeat(np.arange(1, nb + 1), per).astype(float)
    y = np.tile([0, 1], len(b) // 2)
    sig = g.normal(0, 1, p)
    X = g.normal(0, 1, (len(b), p)) + np.outer(y, sig)
    for k in range(1, nb + 1):
        X[b == k] = X[b == k] * (1 + 0.5 * k) + 3.0 * k
    return np.hstack([b[:, None], X]), y, b


def test_unseen_batch_passes_through_unchanged():
    """gamma = 0 and delta = 1 make the transform the identity, which is what 'unharmonised' means."""
    X, y, b = toy()
    tr = np.flatnonzero(b <= 2)
    c = ComBatCtx().fit(X[tr])
    Z = c.transform(X)
    held = np.flatnonzero(b > 2)
    assert c.unseen_ == len(held)
    assert np.allclose(Z[held], X[held, 1:])
    assert not np.allclose(Z[tr], X[tr, 1:])


def test_context_rows_give_every_batch_parameters():
    """With never-evaluated rows from all batches in the fit, no batch is left without parameters."""
    X, y, b = toy()
    ctx, _, _ = toy(seed=1)
    tr = np.flatnonzero(b <= 2)
    c = ComBatCtx(context=ctx).fit(X[tr])
    c.transform(X)
    assert c.unseen_ == 0
    assert set(c.batches_) == set(np.unique(b))


def test_fit_on_all_rows_equals_plain_combat():
    """Without a context block the stage must be exactly rba4.steps.ComBat."""
    X, y, b = toy()
    a = ComBatCtx().fit(X).transform(X)
    r = ComBat().fit(X).transform(X)
    assert np.allclose(a, r)


def test_combat_removes_the_batch_shift_it_was_fitted_on():
    X, y, b = toy()
    Z = ComBatCtx().fit(X).transform(X)
    before = np.array([X[b == k, 1:].mean(0) for k in np.unique(b)]).std(0).mean()
    after = np.array([Z[b == k].mean(0) for k in np.unique(b)]).std(0).mean()
    assert after < before / 10


def test_corrselect_takes_the_stated_fraction_and_is_label_driven():
    X, y, _ = toy()
    s = CorrSelect(0.33).fit(X[:, 1:], y)
    assert s.mask_.sum() == int(0.33 * (X.shape[1] - 1))
    assert s.transform(X[:, 1:]).shape == (len(y), s.mask_.sum())


def test_enet_scores_are_the_regression_output():
    X, y, _ = toy()
    m = ENet(10.0, 0.0).fit(X[:, 1:], y)
    d = m.decision_function(X[:, 1:])
    assert d.shape == y.shape and not np.array_equal(np.unique(d), np.array([0, 1]))
    assert set(np.unique(m.predict(X[:, 1:]))) <= {0, 1}


@pytest.mark.skipif(not PRE.exists(), reason="authors' repository not cloned")
def test_library_combat_reproduces_the_authors_normalised_file():
    """This is what identifies data/old/QTof-B1-8...forMPP.csv as the true input of the ComBat step."""
    import pandas as pd
    import re
    pre = pd.read_csv(PRE, low_memory=False)
    post = pd.read_csv(str(PRE).replace(".csv", "_normalized.csv"), low_memory=False)
    cols = [c for c in pre.columns if re.match(r"B\d_", c)]
    assert len(cols) == 616
    P = np.log2(pre[cols].to_numpy(float)).T
    Q = np.log2(post[cols].to_numpy(float)).T
    b = np.array([int(c.split("_")[0][1]) for c in cols], float)
    X = np.hstack([b[:, None], P])
    Z = ComBat().fit(X).transform(X)
    assert np.abs(Z - Q).max() < 0.01


@pytest.mark.skipif(not (PROC / "deposit.pkl").exists(), reason="run studies/N0252/prepare.py first")
def test_cohort_counts_match_the_paper():
    import pandas as pd
    dep = pd.read_pickle(PROC / "deposit.pkl")
    e = dep[dep.d0_covpos == 1]
    assert len(dep) == 700 and len(e) == 263                       # 700 profiled samples, 263 d0 COV+
    assert int(e.severe.sum()) == 123 and int((e.severe == 0).sum()) == 140   # Figure 1A
    assert int((e.batch <= 6).sum()) == 163 and int((e.batch >= 7).sum()) == 100
    assert dep.shape[1] - 4 == 707                                 # 707 metabolites


@pytest.mark.skipif(not (PROC / "deposit.pkl").exists(), reason="run studies/N0252/prepare.py first")
def test_the_deposit_is_already_batch_corrected():
    """The reason the nine-batch cohort is RAW_MISSING: no batch structure is left in the deposit."""
    import pandas as pd
    dep = pd.read_pickle(PROC / "deposit.pkl")
    L = dep.drop(columns=["batch", "severe", "d0_covpos", "subject"]).to_numpy(float)
    b = dep.batch.to_numpy()
    across = np.median(np.array([L[b == k].mean(0) for k in np.unique(b)]).std(0))
    within = np.median([L[b == k].std(0).mean() for k in np.unique(b)])
    assert across < within / 20
