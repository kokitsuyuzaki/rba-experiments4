"""studies/N0338: the event segmentation, the recursive feature elimination, and the two ways of choosing
how many features the reported model keeps.

`test_one_level_selection_picks_one_model_for_every_fold` and
`test_two_level_selection_is_made_inside_the_training_rows` are the leak test.  This paper's only leaking
path is the choice of operating point, so the test that matters is about the selection and not about a
transform: the recursive elimination and the scaling are inside the fold in both arms, which
`test_every_fitted_step_is_inside_the_fold_in_both_arms` asserts.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0338")]
from pipeline import RandomSelect, SvmRfe, rfe_ranking  # noqa: E402
from rba4 import Pipe, Stage, splits  # noqa: E402
from rba4.core import oof, transform_fold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

STUDY = ROOT / "studies/N0338"
PROC = Path("/data/rba4/processed/N0338")


def _load(name, path):
    """Load a study-local module under a name of its own.

    The feature builder is part of what this study had to write, so it is tested here; but several studies
    have a prepare.py, and a plain `import prepare` would hand a whole-suite session whichever one was
    collected first - the defect tests/conftest.py exists to fix for `pipeline`.
    """
    import importlib.util as iu
    spec = iu.spec_from_file_location(name, path)
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PREP = _load("prepare_N0338", STUDY / "prepare.py")   # noqa: E402


def toy(n=80, p=30, n_signal=5, seed=0):
    g = np.random.default_rng(seed)
    y = np.array(["HR"] * (n // 2) + ["LR"] * (n - n // 2))
    X = g.normal(0, 1, (n, p)) * np.linspace(1, 50, p)        # features on wildly different scales
    X[y == "HR", :n_signal] += 3.0 * np.linspace(1, 50, p)[:n_signal]
    return X, y


def acc_scorer(y, s):
    return float(np.mean((np.asarray(s, float) > 0) == (np.asarray(y) == "LR")))


def pipe(grid=(1, 3, 5, 10, 30)):
    return Pipe([Stage("scale", StandardScaler(), leak=""),
                 Stage("rfe", SvmRfe(n_features=5), leak="")],
                SVC(kernel="linear"),
                grid={"rfe__n_features": list(grid)}, scorer=acc_scorer, inner=3)


# --------------------------------------------------------------------------- the event segmentation
def staircase(n_steps=8, hold=12, step=20.0, noise=0.3, seed=0):
    """A reading-like signal: plateaus joined by rightward jumps, then one large return sweep."""
    g = np.random.default_rng(seed)
    x, y = [], []
    pos = 0.0
    for s in range(n_steps):
        x += [pos] * hold
        y += [0.0] * hold
        pos += step
    x += [0.0] * hold                      # the return sweep
    y += [10.0] * hold
    x = np.array(x) + g.normal(0, noise, len(x))
    y = np.array(y) + g.normal(0, noise, len(y))
    t = np.arange(len(x)) * PREP.DT_MS
    return np.column_stack([t, x, y, x, y])


def test_segmentation_finds_the_plateaus_and_the_jumps():
    a = staircase()
    ev = PREP.segment(PREP.signals(a))
    kinds = [k for k, _, _ in ev]
    assert kinds.count("progressive_fixation") + kinds.count("regressive_fixation") >= 8
    assert kinds.count("progressive_saccade") >= 7, kinds
    assert kinds.count("regressive_saccade") >= 1, "the return sweep is a leftward movement"


def test_a_saccades_direction_is_the_displacement_it_joins():
    """A saccade can occupy a single sample, so its direction cannot come from that sample alone."""
    a = staircase(n_steps=4, hold=10, step=40.0, noise=0.05)
    S = PREP.signals(a)
    for kind, i, j in PREP.segment(S):
        if kind.endswith("saccade"):
            d = S[j - 1, 0] - S[i, 0]
            assert (d > 0) == kind.startswith("progressive"), (kind, d)


def test_fixations_take_the_direction_of_the_preceding_saccade():
    a = staircase(n_steps=5, hold=12, step=30.0, noise=0.05)
    ev = [e for e in PREP.segment(PREP.signals(a)) if e[0].endswith(("fixation", "saccade"))]
    last = None
    for kind, _, _ in ev:
        if kind.endswith("saccade"):
            last = kind.split("_")[0]
        elif last is not None:
            assert kind.startswith(last), (kind, last)


def test_a_short_stable_period_is_a_transient_and_not_a_fixation():
    """"A fixation state is detected when the eyes have remained stable for at least 50 ms", so a stable
    period of two samples at 50 Hz is not one."""
    g = np.random.default_rng(0)
    x = np.r_[np.zeros(30), np.full(2, 20.0), np.full(30, 40.0)] + g.normal(0, 0.05, 62)
    y = g.normal(0, 0.05, 62)
    a = np.column_stack([np.arange(62) * PREP.DT_MS, x, y, x, y])
    ev = PREP.segment(PREP.signals(a))
    assert [k for k, _, _ in ev].count("transient") == 1, ev
    i, j = [(i, j) for k, i, j in ev if k == "transient"][0]
    assert (j - i) * PREP.DT_MS < PREP.FIXATION_MS
    assert 30 <= i <= 32, "the brief stop between the two jumps is the one that was not counted"


def test_the_dispersion_threshold_rises_with_the_recent_noise():
    """"a dynamic threshold ... the sum of a fixed dispersion and a multiple of the running noise", so a
    noisy stretch does not break into spurious saccades."""
    g = np.random.default_rng(1)
    quiet = np.column_stack([np.arange(60) * PREP.DT_MS] + [g.normal(0, 0.02, 60)] * 2 * 2)
    loud = quiet.copy()
    loud[:, 1:] += g.normal(0, 3.0, (60, 4))
    n_quiet = sum(k.endswith("saccade") for k, _, _ in PREP.segment(PREP.signals(quiet)))
    n_loud = sum(k.endswith("saccade") for k, _, _ in PREP.segment(PREP.signals(loud)))
    assert n_quiet == 0
    assert n_loud <= 6, "a dynamic threshold must absorb most of the added noise"


def test_the_feature_vector_is_the_papers_168():
    a = staircase()
    f, counts = PREP.features_of(a)
    assert f.shape == (168,) and np.isfinite(f).all()
    names = PREP.feature_names()
    assert len(names) == 168 and len(set(names)) == 168
    assert sum(n.endswith("__mean") for n in names) == 84
    assert sum("duration" in n for n in names) == 8        # one per event type per statistic


def test_event_parameters_are_what_the_methods_list():
    S = np.column_stack([np.array([1.0, 3.0, 2.0, 6.0]), np.zeros(4), np.zeros(4), np.zeros(4)])
    v = PREP.event_parameters(S, 0, 4)
    assert v[0] == 4 * PREP.DT_MS                                  # duration
    i = {p: 1 + PREP.PARAMS.index(p) * 4 for p in PREP.PARAMS}
    assert v[i["distance"]] == pytest.approx(5.0)                  # |last - first|
    assert v[i["mean"]] == pytest.approx(3.0)
    assert v[i["sd"]] == pytest.approx(np.std([1, 3, 2, 6]))
    assert v[i["range"]] == pytest.approx(5.0)                     # max - min
    assert v[i["accumulated"]] == pytest.approx(2 + 1 + 4)


# --------------------------------------------------------------------------- the elimination
def test_rfe_ranks_the_informative_features_first():
    X, y = toy()
    Z = StandardScaler().fit_transform(X)
    r = rfe_ranking(Z, y)
    assert set(r[:5].tolist()) == {0, 1, 2, 3, 4}
    assert sorted(r.tolist()) == list(range(X.shape[1]))


def test_svm_rfe_keeps_exactly_n_features_and_caches_on_the_fitting_rows():
    X, y = toy()
    Z = StandardScaler().fit_transform(X)
    s = SvmRfe(n_features=7).fit(Z, y)
    assert s.get_support().sum() == 7 and s.transform(Z).shape == (len(y), 7)
    a = SvmRfe(n_features=3).fit(Z[:50], y[:50]).ranking_
    b = SvmRfe(n_features=9).fit(Z[:50], y[:50]).ranking_
    c = SvmRfe(n_features=3).fit(Z[20:], y[20:]).ranking_
    assert np.array_equal(a, b), "the ranking does not depend on how many features are kept"
    assert not np.array_equal(a, c), "but it does depend on which rows it was fitted on"


def test_random_select_draws_without_replacement_and_ignores_the_labels():
    X, y = toy()
    m = RandomSelect(11, random_state=3).fit(X, y)
    assert m.get_support().sum() == 11
    assert np.array_equal(m.get_support(), RandomSelect(11, random_state=3).fit(X, None).get_support())


# --------------------------------------------------------------------------- the leak test
@pytest.mark.parametrize("leaky", [frozenset(), frozenset({"tuning"})])
def test_every_fitted_step_is_inside_the_fold_in_both_arms(leaky):
    """Neither the scaler nor the elimination is a leaking path, so a changed test fold cannot move them."""
    X, y = toy()
    tr, te = splits(y, "stratified", 5, 0)[0]
    p = pipe()
    a = dict(transform_fold(p, X, y, tr, te, leaky, seed=0)[3])
    Xb = X.copy()
    Xb[te] = np.random.default_rng(5).normal(0, 50, Xb[te].shape)
    b = dict(transform_fold(p, Xb, y, tr, te, leaky, seed=0)[3])
    assert np.allclose(a["scale"].mean_, b["scale"].mean_)
    assert np.array_equal(a["rfe"].ranking_, b["rfe"].ranking_)


def test_one_level_selection_picks_one_model_for_every_fold():
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    r = oof(pipe(), X, y, folds, leaky={"tuning"}, seed=0, nested=False)
    assert len({int(p["rfe__n_features"]) for p in r["params"]}) == 1


def test_two_level_selection_is_made_inside_the_training_rows():
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    r = oof(pipe(), X, y, folds, leaky=frozenset(), seed=0, nested=True)
    assert len(r["params"]) == len(folds)
    assert {int(p["rfe__n_features"]) for p in r["params"]} <= {1, 3, 5, 10, 30}


def test_the_two_arms_score_the_same_samples():
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    a = oof(pipe(), X, y, folds, leaky={"tuning"}, seed=0, nested=False)
    b = oof(pipe(), X, y, folds, leaky=frozenset(), seed=0, nested=True)
    assert np.array_equal(np.sort(a["index"]), np.sort(b["index"]))


def test_the_reported_arm_is_the_maximum_of_the_curve():
    """Condition A's accuracy must equal the best single-size accuracy of the same cross-validation."""
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    best = 0.0
    for k in (1, 3, 5, 10, 30):
        p = pipe()
        p.grid = {}
        p.stages[1].obj.n_features = k
        r = oof(p, X, y, folds, leaky=frozenset(), seed=0, nested=False)
        best = max(best, float((r["pred"] == r["y"]).mean()))
    a = oof(pipe(), X, y, folds, leaky={"tuning"}, seed=0, nested=False)
    assert float((a["pred"] == a["y"]).mean()) == pytest.approx(best)


# --------------------------------------------------------------------------- the deposit itself
@pytest.mark.skipif(not (PROC / "features.npz").exists(), reason="run studies/N0338/prepare.py first")
def test_cohort_matches_the_paper():
    d = np.load(PROC / "features.npz", allow_pickle=True)
    assert d["X"].shape == (185, 168)
    assert (d["y"] == "HR").sum() == 97 and (d["y"] == "LR").sum() == 88
    assert np.isfinite(d["X"]).all()
    # the labels come from the deposited code key, not from any ordering of the files
    assert all((i[-1] in "12") == (lab == "HR") for i, lab in zip(d["ids"], d["y"]))


# --------------------------------------------------------------------------- the bootstrap's own metric
def _run_module():
    """Load this study's run.py under a name of its own.

    Several studies have a run.py, so a plain `import run` would hand a whole-suite session whichever one
    was collected first - the same defect tests/conftest.py exists to fix for `pipeline`.
    """
    import importlib.util as iu
    spec = iu.spec_from_file_location("run_N0338", ROOT / "studies/N0338/run.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_bootstrap_metric_agrees_with_the_recorded_one():
    """run.py computes one metric directly inside its bootstrap loops instead of calling
    rba4.metrics.evaluate two thousand times over; the two must agree exactly on real predictions."""
    from rba4.metrics import evaluate
    m = _run_module()
    g = np.random.default_rng(0)
    y = np.array(["HR"] * 20 + ["LR"] * 12)
    s = g.random(32)
    p = np.where(s > 0.5, "LR", "HR")
    e = evaluate(y, s, p, "binary")
    for k in ("accuracy", "balanced_accuracy", "auroc", "f1"):
        assert m.metric_value(y, s, p, k) == pytest.approx(e[k], abs=1e-12), k


def test_the_bootstrap_metric_refuses_a_one_class_resample():
    m = _run_module()
    with pytest.raises(ValueError):
        m.metric_value(np.array(["a", "a", "a"]), np.array([0.1, 0.2, 0.3]),
                       np.array(["a", "a", "a"]), "accuracy")
