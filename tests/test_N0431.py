"""studies/N0431: PAM at shrinkage threshold 0, the median centring, and what each condition may see.

`test_corrected_fold_ignores_the_held_out_array` is the leak test.
`test_median_centring_cannot_move_a_pam_prediction` is the study's substantive claim about its second
fitted step: it is an identity map as far as this estimator is concerned, so its contribution is zero by
algebra and not by measurement, and run.py's C_centre and K_centre conditions must come out identical to A
and B.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0431")]
from pipeline import MedianCentre, Pam, Rma, median_polish, quantile_apply  # noqa: E402
from rba4 import Pipe, Stage, splits  # noqa: E402
from rba4.core import transform_fold  # noqa: E402

PROC = Path("/data/rba4/processed/N0431")
N_ARR, N_SET, N_PROBE = 14, 40, 11


def toy(n=N_ARR, n_sets=N_SET, n_probes=N_PROBE, seed=0):
    g = np.random.default_rng(seed)
    y = np.array(["FTE"] * (n - 5) + ["HGSC"] * 5)
    chip = g.normal(0, 0.3, n)
    probe = g.normal(0, 1.0, (n_sets, n_probes))
    expr = g.normal(7, 1.0, n_sets)
    E = np.tile(expr, (n, 1))
    E[y == "HGSC", :5] -= 3.0
    X = np.empty((n, n_sets * n_probes))
    for s in range(n_sets):
        X[:, s * n_probes:(s + 1) * n_probes] = 2.0 ** (E[:, [s]] + probe[s][None, :] + chip[:, None])
    groups = [(np.arange(n_sets), np.arange(n_sets * n_probes).reshape(n_sets, n_probes))]
    return X, y, groups


def pipe(groups, n_sets=N_SET):
    return Pipe([Stage("rma", Rma(groups=groups, n_sets=n_sets), leak="L2"),
                 Stage("centre", MedianCentre(), leak="L2")], Pam(threshold=0.0))


# --------------------------------------------------------------------------- PAM
def test_pam_at_threshold_zero_keeps_the_class_means_as_centroids():
    g = np.random.default_rng(1)
    X = g.normal(0, 1, (30, 20))
    y = np.array(["a"] * 17 + ["b"] * 13)
    m = Pam(threshold=0.0).fit(X, y)
    assert np.allclose(m.centroid_[0], X[y == "a"].mean(0))
    assert np.allclose(m.centroid_[1], X[y == "b"].mean(0))
    assert m.n_used_ == 20


def test_pam_shrinks_towards_the_overall_mean_as_the_threshold_rises():
    g = np.random.default_rng(2)
    X = g.normal(0, 1, (30, 20))
    X[:15, :4] += 3.0
    y = np.array(["a"] * 15 + ["b"] * 15)
    used = [Pam(threshold=t).fit(X, y).n_used_ for t in (0.0, 1.0, 3.0, 50.0)]
    assert used == sorted(used, reverse=True) and used[0] == 20 and used[-1] == 0
    far = Pam(threshold=50.0).fit(X, y)
    assert np.allclose(far.centroid_[0], far.centroid_[1])


def test_pam_discriminant_is_the_weighted_distance_minus_twice_the_log_prior():
    g = np.random.default_rng(3)
    X = g.normal(0, 1, (24, 15))
    y = np.array(["a"] * 16 + ["b"] * 8)
    m = Pam(threshold=0.0).fit(X, y)
    d = m.discriminant(X)
    w = (m.s_ + m.s0_) ** 2
    manual = np.stack([(((X - c) ** 2) / w).sum(1) - 2 * np.log(p)
                       for c, p in zip(m.centroid_, m.prior_)], 1)
    assert np.allclose(d, manual)
    assert np.array_equal(m.predict(X), m.classes_[np.argmin(d, 1)])
    p = m.predict_proba(X)
    assert p.shape == (24, 2) and np.allclose(p.sum(1), 1.0)


def test_pam_separates_a_planted_signal():
    X, y, groups = toy()
    V = Rma(groups=groups, n_sets=N_SET).fit(X).transform(X)
    assert (Pam(threshold=0.0).fit(V, y).predict(V) == y).mean() == 1.0


# --------------------------------------------------------------------------- the algebraic no-op
@pytest.mark.parametrize("rows", [slice(None), slice(0, 9), slice(3, 14)])
def test_median_centring_cannot_move_a_pam_prediction(rows):
    """Whichever rows the medians are taken over, a per-gene shift leaves PAM where it was."""
    g = np.random.default_rng(4)
    X = g.normal(0, 1, (14, 30)) + g.normal(0, 5, 30)
    y = np.array(["FTE"] * 9 + ["HGSC"] * 5)
    c = MedianCentre().fit(X[rows])
    Z = c.transform(X)
    tr = np.arange(0, 11)
    a = Pam(threshold=0.0).fit(X[tr], y[tr])
    b = Pam(threshold=0.0).fit(Z[tr], y[tr])
    assert np.array_equal(a.predict(X), b.predict(Z))
    assert np.allclose(a.discriminant(X), b.discriminant(Z))
    assert np.allclose(a.s_, b.s_) and a.s0_ == pytest.approx(b.s0_)


def test_median_centre_subtracts_the_fitting_rows_median():
    g = np.random.default_rng(5)
    X = g.normal(0, 1, (10, 7))
    c = MedianCentre().fit(X[:6])
    assert np.allclose(c.transform(X), X - np.median(X[:6], axis=0))


# --------------------------------------------------------------------------- the leak test
@pytest.mark.parametrize("leaky", [frozenset(), frozenset({"rma"}), frozenset({"centre"}),
                                   frozenset({"rma", "centre"})])
def test_each_stage_is_fitted_on_exactly_the_rows_its_condition_allows(leaky):
    """The fit scope itself, checked against the rows rather than against a perturbation.

    A perturbation test can pass for the wrong reason: a per-gene median over 37 arrays survives one array
    being replaced whenever the replacement stays on the same side of the middle, so "the fit did not move"
    is not evidence that the fit was restricted.  Here the fitted parameters are compared with the same
    quantities recomputed over the rows the condition names.
    """
    X, y, groups = toy()
    tr, te = splits(y, "loo")[5]
    f = dict(transform_fold(pipe(groups), X, y, tr, te, leaky, seed=0)[3])

    from pipeline import quantile_reference
    want_rows = np.arange(len(y)) if "rma" in leaky else tr
    assert np.allclose(f["rma"].ref_, quantile_reference(X[want_rows]))

    Z = f["rma"].transform(X)
    # the median centring sees the RMA output of every row, fitted on the rows its condition names
    want_rows = np.arange(len(y)) if "centre" in leaky else tr
    assert np.allclose(f["centre"].median_, np.median(Z[want_rows], axis=0))


@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"rma"}), True),
                                                 (frozenset({"rma", "centre"}), True)])
def test_corrected_fold_ignores_the_held_out_array(leaky, should_change):
    X, y, groups = toy()
    tr, te = splits(y, "loo")[5]
    p = pipe(groups)
    a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(9)
    Xb = X.copy()
    Xb[te] = np.exp(g.normal(8, 2.0, Xb[te].shape))
    b = transform_fold(p, Xb, y, tr, te, leaky, seed=0)

    fa, fb = dict(a[3]), dict(b[3])
    same_fit = (np.allclose(fa["rma"].ref_, fb["rma"].ref_)
                and np.allclose(fa["rma"].affinity_, fb["rma"].affinity_)
                and np.allclose(fa["centre"].median_, fb["centre"].median_))
    same_train = np.allclose(a[0], b[0])
    if should_change:
        assert not (same_fit and same_train), f"{sorted(leaky)} must depend on the held-out array"
    else:
        assert same_fit and same_train, "condition B must not depend on the held-out array"


def test_the_two_steps_are_both_label_free():
    """Neither fitted step may use a class, which is what makes this paper an unsupervised-only case."""
    X, y, groups = toy()
    yflip = np.where(y == "FTE", "HGSC", "FTE")
    r1 = Rma(groups=groups, n_sets=N_SET).fit(X, y)
    r2 = Rma(groups=groups, n_sets=N_SET, cache=False).fit(X, yflip)
    assert np.allclose(r1.affinity_, r2.affinity_) and np.allclose(r1.ref_, r2.ref_)
    assert np.allclose(MedianCentre().fit(X, y).median_, MedianCentre().fit(X, yflip).median_)


# --------------------------------------------------------------------------- the deposit itself
@pytest.mark.skipif(not (PROC / "matrix.npz").exists(),
                    reason="run studies/N0431/prepare.R then prepare.py first")
def test_deposit_is_the_input_to_the_normalisation():
    d = np.load(PROC / "matrix.npz", allow_pickle=True)
    assert d["X"].shape == (37, 604258) and len(d["sets"]) == 54675
    assert (d["tissue"] == "HGSC").sum() == 13 and (d["tissue"] != "HGSC").sum() == 24
    assert (d["cycle"] == "Luteal").sum() == 12 and (d["cycle"] == "Follicular").sum() == 12
    assert d["counts"].sum() == d["X"].shape[1]
    assert (d["X"] > 0).all()


# --------------------------------------------------------------------------- the bootstrap's own metric
def _run_module():
    """Load this study's run.py under a name of its own.

    Several studies have a run.py, so a plain `import run` would hand a whole-suite session whichever one
    was collected first - the same defect tests/conftest.py exists to fix for `pipeline`.
    """
    import importlib.util as iu
    spec = iu.spec_from_file_location("run_N0431", ROOT / "studies/N0431/run.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_bootstrap_metric_agrees_with_the_recorded_one():
    """run.py computes one metric directly inside its bootstrap loops instead of calling
    rba4.metrics.evaluate two thousand times over; the two must agree exactly on real predictions."""
    from rba4.metrics import evaluate
    m = _run_module()
    g = np.random.default_rng(0)
    y = np.array(["FTE"] * 20 + ["HGSC"] * 12)
    s = g.random(32)
    p = np.where(s > 0.5, "HGSC", "FTE")
    e = evaluate(y, s, p, "binary")
    for k in ("accuracy", "balanced_accuracy", "auroc", "f1"):
        assert m.metric_value(y, s, p, k) == pytest.approx(e[k], abs=1e-12), k


def test_the_bootstrap_metric_refuses_a_one_class_resample():
    m = _run_module()
    with pytest.raises(ValueError):
        m.metric_value(np.array(["a", "a", "a"]), np.array([0.1, 0.2, 0.3]),
                       np.array(["a", "a", "a"]), "accuracy")
