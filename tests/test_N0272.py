"""studies/N0272 adds three fitted steps: an across-sample quantile normalisation, a variability
probe filter and a Boruta pre-selection.  The first two are the leaking steps, so what matters is
that each really is fitted on the rows it is given and applied unchanged to the others.
"""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0272"))

from pipeline import QuantileNorm, Logit2, SdKeep, BorutaSelect
from rba4 import Pipe, Stage, transform_fold

PROC = Path("/data/rba4/processed/N0272")


def beta(n=40, p=60, seed=0):
    g = np.random.default_rng(seed)
    return g.beta(2, 2, (n, p)).astype(np.float32)


def test_quantile_norm_gives_every_sample_the_reference_distribution():
    X = beta()
    Z = QuantileNorm().fit(X).transform(X)
    ref = np.sort(Z[0])
    for i in range(len(Z)):
        assert np.allclose(np.sort(Z[i]), ref, atol=1e-5)


def test_quantile_norm_preserves_the_within_sample_order():
    X = beta(seed=1)
    Z = QuantileNorm().fit(X).transform(X)
    for i in range(len(Z)):
        assert np.array_equal(np.argsort(X[i], kind="stable"), np.argsort(Z[i], kind="stable"))


def test_quantile_norm_reference_comes_only_from_the_fitting_rows():
    """A held-out sample must be mapped onto the training reference, not help to define it."""
    X = beta(seed=2)
    tr = np.arange(20)
    q = QuantileNorm().fit(X[tr])
    assert np.allclose(q.ref_, np.sort(X[tr], axis=1).mean(0), atol=1e-6)
    Z = q.transform(X)
    assert np.allclose(np.sort(Z[25]), q.ref_, atol=1e-5)


def test_logit2_is_a_per_value_transform():
    X = beta(seed=3)
    a = Logit2().transform(X)
    b = Logit2().fit(X[:5]).transform(X)
    assert np.allclose(a, b)                              # nothing is learned
    assert np.allclose(a, np.log2(X / (1 - X)), atol=1e-4)


def test_sd_filter_uses_the_fitting_rows_only():
    g = np.random.default_rng(4)
    X = np.hstack([g.normal(0, 3, (40, 5)), g.normal(0, 0.01, (40, 20))])
    X[20:, 5:10] = g.normal(0, 5, (20, 5))                 # variable only in the held-out rows
    tr = np.arange(20)
    m = SdKeep(0.4, min_k=1).fit(X[tr]).get_support()
    assert m[:5].all() and not m[5:].any()
    assert SdKeep(0.4, min_k=1).fit(X).get_support()[5:10].all()


def test_sd_filter_falls_back_rather_than_emptying_a_fold():
    X = np.random.default_rng(5).normal(0, 0.001, (30, 50))
    s = SdKeep(0.4, min_k=7).fit(X)
    assert s.get_support().sum() == 7


def test_boruta_recovers_a_planted_signal_and_is_fitted_in_fold():
    g = np.random.default_rng(6)
    y = np.repeat([0, 1], 30)
    X = g.normal(0, 1, (60, 40))
    X[:, 3] += 4 * y
    X[:, 17] -= 4 * y
    b = BorutaSelect(max_iter=20, n_estimators=50, min_k=1).fit(X, y)
    assert b.get_support()[[3, 17]].all()
    assert b.get_support().sum() <= 10


def test_pipeline_stages_respect_the_leaky_set():
    """With nothing leaky the held-out rows must not touch the normalisation reference."""
    X = beta(n=30, p=50, seed=7)
    y = np.repeat([0, 1], 15)
    pipe = Pipe([Stage("qnorm", QuantileNorm(), leak="L2"),
                 Stage("mval", Logit2(), leak=""),
                 Stage("sdfilter", SdKeep(0.0), leak="L2")], None)
    tr, te = np.arange(20), np.arange(20, 30)
    _, _, _, fitted = transform_fold(pipe, X, y, tr, te, frozenset(), seed=0)
    ref_in = dict(fitted)["qnorm"].ref_
    assert np.allclose(ref_in, np.sort(X[tr], axis=1).mean(0), atol=1e-6)
    _, _, _, fitted = transform_fold(pipe, X, y, tr, te, frozenset({"qnorm"}), seed=0)
    ref_all = dict(fitted)["qnorm"].ref_
    assert np.allclose(ref_all, np.sort(X, axis=1).mean(0), atol=1e-6)
    assert not np.allclose(ref_in, ref_all)


@pytest.mark.skipif(not (PROC / "samples.pkl").exists(), reason="run studies/N0272/prepare.py first")
def test_labels_match_the_paper():
    import pandas as pd
    s5 = pd.read_pickle(PROC / "samples.pkl")
    assert len(s5) == 255
    assert s5.Hypertension_type.value_counts().to_dict() == {"PA": 101, "CS": 57, "PPGL": 55, "PHT": 42}
    assert int(s5.eht.sum()) == 213 and int((s5.eht == 0).sum()) == 42
