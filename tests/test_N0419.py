"""studies/N0419: the RMA reimplementation, the J5 screen, and what each condition is allowed to see.

`test_corrected_fold_ignores_the_held_out_array` is the leak test.  The rest pin down the two pieces that
had to be written from scratch: Tukey's median polish with affy's stopping rule, and caGEDA's J5 statistic.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0419")]
from pipeline import (J5Select, Rma, j5_scores, median_polish,  # noqa: E402
                      quantile_apply, quantile_reference)
from rba4 import Pipe, Stage, splits  # noqa: E402
from rba4.core import transform_fold  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402

PROC = Path("/data/rba4/processed/N0419")
N_ARR, N_SET, N_PROBE = 12, 40, 11


def toy(n=N_ARR, n_sets=N_SET, n_probes=N_PROBE, seed=0):
    """Arrays whose true expression differs between two classes in the first few probe sets."""
    g = np.random.default_rng(seed)
    y = np.array(["C"] * (n // 3 * 2) + ["PE"] * (n - n // 3 * 2))
    chip = g.normal(0, 0.3, n)                      # per-array scale, what quantile normalisation removes
    probe = g.normal(0, 1.0, (n_sets, n_probes))    # probe affinities
    expr = g.normal(7, 1.0, n_sets)
    E = np.tile(expr, (n, 1))
    E[y == "PE", :4] += 3.0
    X = np.empty((n, n_sets * n_probes))
    for s in range(n_sets):
        X[:, s * n_probes:(s + 1) * n_probes] = 2.0 ** (E[:, [s]] + probe[s][None, :] + chip[:, None])
    groups = [(np.arange(n_sets), np.arange(n_sets * n_probes).reshape(n_sets, n_probes))]
    return X, y, groups


def pipe(groups, n_sets=N_SET, threshold=3.0):
    return Pipe([Stage("rma", Rma(groups=groups, n_sets=n_sets), leak="L2"),
                 Stage("j5", J5Select(threshold=threshold), leak="L1")], GaussianNB())


# --------------------------------------------------------------------------- median polish
def test_median_polish_recovers_an_additive_table_exactly():
    r = np.array([1.0, -2.0, 0.5, 0.0, 2.5])
    c = np.array([0.0, 3.0, -1.0, 7.0])
    M = (r[:, None] + c[None, :])[None, :, :]
    chip, probe = median_polish(M)
    # t + c is recovered up to the constant that median polish moves into the row effects
    assert np.allclose(chip[0] - chip[0].mean(), c - c.mean(), atol=1e-9)
    assert np.allclose(probe[0] - probe[0].mean(), r - r.mean(), atol=1e-9)


def test_median_polish_is_unmoved_by_a_single_wild_probe():
    g = np.random.default_rng(1)
    r, c = g.normal(0, 1, 11), g.normal(0, 1, 12)
    M = (r[:, None] + c[None, :])[None, :, :]
    bad = M.copy()
    bad[0, 3, :] += 50.0
    a, b = median_polish(M)[0], median_polish(bad)[0]
    # the contrasts between arrays are what RMA is read for; the absolute level moves with median(r)
    assert np.allclose(a - a.mean(), b - b.mean(), atol=1e-6)


def test_median_polish_stops_where_affy_stops():
    """Ten iterations at most, and each probe set frozen when |1 - old/new| drops below 0.01."""
    g = np.random.default_rng(2)
    M = g.normal(0, 1, (6, 11, 12))
    a = median_polish(M, n_iter=10, eps=0.01)[0]
    b = median_polish(M, n_iter=200, eps=0.01)[0]
    assert np.allclose(a, b), "the stopping rule, not the iteration cap, must end the polish"
    c = median_polish(M, n_iter=200, eps=0.0)[0]
    assert not np.allclose(a, c, atol=1e-6), "running to convergence must differ, or eps does nothing"


# --------------------------------------------------------------------------- quantile normalisation
def test_quantile_normalisation_gives_every_array_the_reference_distribution():
    g = np.random.default_rng(3)
    X = np.exp(g.normal(0, 1, (5, 200))) * np.array([1.0, 2.0, 0.5, 3.0, 1.5])[:, None]
    ref = quantile_reference(X)
    Q = quantile_apply(X, ref)
    for i in range(len(X)):
        assert np.allclose(np.sort(Q[i]), ref)
        assert (np.argsort(np.argsort(Q[i])) == np.argsort(np.argsort(X[i]))).all()


def test_quantile_normalisation_averages_the_reference_over_ties():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.array([[5.0, 5.0, 9.0, 1.0]])
    q = quantile_apply(x, ref)[0]
    assert np.allclose(q, [2.5, 2.5, 4.0, 1.0])


# --------------------------------------------------------------------------- the RMA extension
def test_rma_recovers_the_planted_chip_effects_and_ranks_the_classes():
    X, y, groups = toy()
    V = Rma(groups=groups, n_sets=N_SET).fit(X).transform(X)
    assert V.shape == (len(y), N_SET)
    # the planted class difference is in the first four probe sets and nowhere else
    d = V[y == "PE"].mean(0) - V[y == "C"].mean(0)
    assert (d[:4] > 2.0).all() and (np.abs(d[4:]) < 1.0).all()


def test_rma_transform_is_the_median_polish_chip_effect_on_the_fitting_arrays():
    """The frozen-affinity extension must agree with the in-sample estimate, or A is not the paper's RMA."""
    X, y, groups = toy()
    r = Rma(groups=groups, n_sets=N_SET).fit(X)
    Q = np.log2(quantile_apply(X, r.ref_))
    chip, _ = median_polish(np.moveaxis(Q[:, groups[0][1].ravel()].reshape(len(X), N_SET, N_PROBE), 0, 2))
    assert np.allclose(r.transform(X), chip.T, atol=1e-9)


def test_rma_fit_cache_is_keyed_on_the_fitting_rows():
    X, y, groups = toy()
    a = Rma(groups=groups, n_sets=N_SET).fit(X[:8])
    b = Rma(groups=groups, n_sets=N_SET).fit(X[:8])
    c = Rma(groups=groups, n_sets=N_SET).fit(X[4:])
    assert np.array_equal(a.affinity_, b.affinity_) and np.array_equal(a.ref_, b.ref_)
    assert not np.allclose(a.affinity_, c.affinity_)


# --------------------------------------------------------------------------- the J5 screen
def test_j5_is_the_mean_difference_over_its_own_average():
    g = np.random.default_rng(4)
    V = g.normal(0, 1, (10, 50))
    y = np.array(["C"] * 6 + ["PE"] * 4)
    s = j5_scores(V, y)
    d = V[y == "PE"].mean(0) - V[y == "C"].mean(0)
    assert np.allclose(s, d / np.abs(d).mean())
    assert abs(np.abs(s).mean() - 1.0) < 1e-12, "by construction the mean |J5| is one"


def test_j5_select_cuts_on_the_magnitude_and_keeps_at_least_min_k():
    g = np.random.default_rng(5)
    V = g.normal(0, 1, (10, 50))
    y = np.array(["C"] * 6 + ["PE"] * 4)
    sel = J5Select(threshold=1.0).fit(V, y)
    assert np.array_equal(sel.get_support(), np.abs(sel.j5_) >= 1.0)
    hard = J5Select(threshold=1e6, min_k=3).fit(V, y)
    assert hard.get_support().sum() == 3 and hard.fallback_


# --------------------------------------------------------------------------- the leak test
@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"rma"}), True),
                                                 (frozenset({"j5"}), True),
                                                 (frozenset({"rma", "j5"}), True)])
def test_corrected_fold_ignores_the_held_out_array(leaky, should_change):
    X, y, groups = toy()
    tr, te = splits(y, "loo")[3]
    p = pipe(groups)
    a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(7)
    Xb, yb = X.copy(), y.copy()
    Xb[te] = np.exp(g.normal(8, 2.0, Xb[te].shape))      # a wholly different array in the held-out slot
    yb[te] = "PE" if y[te][0] == "C" else "C"
    b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same_train = a[0].shape == b[0].shape and np.allclose(a[0], b[0])
    fa, fb = dict(a[3]), dict(b[3])
    same_sel = np.array_equal(fa["j5"].get_support(), fb["j5"].get_support())
    # what a leak *is*: a parameter of a fitted step that moves when the held-out array moves.  The mask
    # itself can survive a perturbation -- the planted signal is far above the threshold -- while the
    # statistic it was cut from does not, so the fitted parameters are what the test looks at.
    same_fit = (np.allclose(fa["rma"].ref_, fb["rma"].ref_)
                and np.allclose(fa["rma"].affinity_, fb["rma"].affinity_)
                and np.allclose(fa["j5"].j5_, fb["j5"].j5_))
    if should_change:
        assert not (same_train and same_sel and same_fit), \
            f"{sorted(leaky)} must depend on the held-out array"
    else:
        assert same_train, "condition B's training matrix must not depend on the held-out array"
        assert same_sel, "condition B's screened probe sets must not depend on the held-out array"
        assert same_fit, "condition B's fitted steps must not depend on the held-out array"


# --------------------------------------------------------------------------- the deposit itself
@pytest.mark.skipif(not (PROC / "matrix.npz").exists(),
                    reason="run studies/N0419/prepare.R then prepare.py first")
def test_deposit_is_the_input_to_the_normalisation():
    d = np.load(PROC / "matrix.npz", allow_pickle=True)
    assert d["X"].shape == (12, 604258) and len(d["sets"]) == 54675
    assert (d["y"] == "PE").sum() == 4 and (d["y"] == "C").sum() == 8
    # probe-level, not summarised: every probe set must still have all of its probes
    assert d["counts"].sum() == d["X"].shape[1]
    assert (d["X"] > 0).all(), "background-corrected PM intensities are strictly positive"


# --------------------------------------------------------------------------- the bootstrap's own metric
def _run_module():
    """Load this study's run.py under a name of its own.

    Several studies have a run.py, so a plain `import run` would hand a whole-suite session whichever one
    was collected first - the same defect tests/conftest.py exists to fix for `pipeline`.
    """
    import importlib.util as iu
    spec = iu.spec_from_file_location("run_N0419", ROOT / "studies/N0419/run.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_bootstrap_metric_agrees_with_the_recorded_one():
    """run.py computes one metric directly inside its bootstrap loops instead of calling
    rba4.metrics.evaluate two thousand times over; the two must agree exactly on real predictions."""
    from rba4.metrics import evaluate
    m = _run_module()
    g = np.random.default_rng(0)
    y = np.array(["C"] * 20 + ["PE"] * 12)
    s = g.random(32)
    p = np.where(s > 0.5, "PE", "C")
    e = evaluate(y, s, p, "binary")
    for k in ("accuracy", "balanced_accuracy", "auroc", "f1"):
        assert m.metric_value(y, s, p, k) == pytest.approx(e[k], abs=1e-12), k


def test_the_bootstrap_metric_refuses_a_one_class_resample():
    m = _run_module()
    with pytest.raises(ValueError):
        m.metric_value(np.array(["a", "a", "a"]), np.array([0.1, 0.2, 0.3]),
                       np.array(["a", "a", "a"]), "accuracy")
