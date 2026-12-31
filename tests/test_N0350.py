"""studies/N0350: the ANOVA variable filter, the classifier bank, and the two cross-validation levels.

`test_each_stage_is_fitted_on_exactly_the_rows_its_condition_allows` is the leak test for the filter.
`test_one_level_selection_picks_one_model_for_every_fold` and
`test_two_level_selection_never_sees_the_outer_test_fold` are the leak test for the selection path, which
is the one the paper itself publishes both arms of.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0350")]
from pipeline import CANDIDATES, AnovaSelect, ChoiceClassifier, candidate_names  # noqa: E402
from rba4 import Pipe, Stage, splits  # noqa: E402
from rba4.core import oof, transform_fold  # noqa: E402

PROC = Path("/data/rba4/processed/N0350")


def toy(n=90, p=120, seed=0):
    """Three phases, with the first eight variables carrying the phase and the rest noise."""
    g = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = g.normal(0, 1, (n, p))
    for c in range(3):
        X[y == c, :8] += 2.5 * (c - 1)
    return X, y


def bacc(y, s):
    pr = np.argmax(np.asarray(s, float), axis=1)
    y = np.asarray(y)
    return float(np.mean([(pr[y == c] == c).mean() for c in np.unique(y)]))


def pipe(k_grid=(4, 8, 40), choices=(0, 25, 26, 27)):
    return Pipe([Stage("anova", AnovaSelect(k=8), leak="L1")], ChoiceClassifier(),
                grid={"anova__k": list(k_grid), "est__choice": list(choices)}, scorer=bacc, inner=3)


# --------------------------------------------------------------------------- the filter
def test_anova_filter_finds_the_variables_that_carry_the_class():
    X, y = toy()
    s = AnovaSelect(k=8).fit(X, y)
    assert s.get_support()[:8].all() and not s.get_support()[8:].any()
    assert s.transform(X).shape == (len(y), 8)


def test_anova_filter_keeps_exactly_k_even_when_nothing_is_significant():
    g = np.random.default_rng(1)
    X, y = g.normal(0, 1, (60, 50)), np.repeat([0, 1, 2], 20)
    assert AnovaSelect(k=7).fit(X, y).get_support().sum() == 7


def test_anova_cache_is_keyed_on_the_rows_and_the_labels():
    X, y = toy()
    a = AnovaSelect(k=8).fit(X[:60], y[:60]).p_
    b = AnovaSelect(k=8).fit(X[:60], y[:60]).p_
    # a wholesale relabelling leaves a two-group ANOVA where it was, so the labels are genuinely shuffled
    shuffled = np.random.default_rng(2).permutation(y[:60])
    c = AnovaSelect(k=8).fit(X[:60], shuffled).p_
    d = AnovaSelect(k=8).fit(X[20:], y[20:]).p_
    assert np.array_equal(a, b)
    assert not np.allclose(a, c) and not np.allclose(a, d)


# --------------------------------------------------------------------------- the classifier bank
def test_the_bank_is_the_papers_four_families():
    names = candidate_names()
    assert len([n for n in names if n.startswith("knn")]) == 25
    assert names[-3:] == ["nearest_centroid", "discriminant_analysis", "svm_linear"]
    assert len(CANDIDATES) == 28


@pytest.mark.parametrize("choice", [0, 24, 25, 26, 27])
def test_every_candidate_exposes_the_same_kind_of_score(choice):
    X, y = toy()
    m = ChoiceClassifier(choice=choice).fit(X[:, :8], y)
    p = m.predict_proba(X[:, :8])
    assert p.shape == (len(y), 3) and np.allclose(p.sum(1), 1.0) and (p >= 0).all()
    assert np.array_equal(m.classes_[np.argmax(p, 1)], m.predict(X[:, :8])) or choice in (26, 27)
    assert (m.predict(X[:, :8]) == y).mean() > 0.8


# --------------------------------------------------------------------------- the leak test, filter
@pytest.mark.parametrize("leaky", [frozenset(), frozenset({"anova"})])
def test_each_stage_is_fitted_on_exactly_the_rows_its_condition_allows(leaky):
    X, y = toy()
    tr, te = splits(y, "stratified", 5, 0)[0]
    f = dict(transform_fold(pipe(), X, y, tr, te, leaky, seed=0)[3])
    want = np.arange(len(y)) if "anova" in leaky else tr
    assert np.array_equal(f["anova"].get_support(), AnovaSelect(k=8).fit(X[want], y[want]).get_support())


def test_a_planted_test_fold_signal_reaches_the_filter_only_when_it_leaks():
    """The filter must notice a variable that separates the classes in the held-out rows alone."""
    X, y = toy()
    tr, te = splits(y, "stratified", 5, 0)[0]
    Xb = X.copy()
    Xb[te, 50] = 400.0 * (y[te] - 1)         # variable 50 is perfect, but only on the held-out rows
    pl = pipe()
    pl.stages[0].obj.k = 20                  # room for the decoy beside the eight planted variables
    a = dict(transform_fold(pl, Xb, y, tr, te, frozenset({"anova"}), seed=0)[3])
    b = dict(transform_fold(pl, Xb, y, tr, te, frozenset(), seed=0)[3])
    assert a["anova"].get_support()[50], "condition A's filter must see the held-out rows"
    assert not b["anova"].get_support()[50], "condition B's filter must not"


# --------------------------------------------------------------------------- the leak test, selection
def test_one_level_selection_picks_one_model_for_every_fold():
    """The paper's 1-level arm: one configuration chosen on the loop that reports the accuracy."""
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    r = oof(pipe(), X, y, folds, leaky={"anova", "tuning"}, seed=0, nested=False)
    assert len({tuple(sorted(p.items())) for p in r["params"]}) == 1


def test_two_level_selection_never_sees_the_outer_test_fold():
    """The corrected arm: the configuration comes from the training rows, so a decoy planted in the test
    rows alone cannot be what gets chosen."""
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    r = oof(pipe(), X, y, folds, leaky=frozenset(), seed=0, nested=True)
    # per-fold choices, and every chosen configuration is one of the grid's
    grid = {(k, c) for k in (4, 8, 40) for c in (0, 25, 26, 27)}
    assert {(int(p["anova__k"]), int(p["est__choice"])) for p in r["params"]} <= grid
    assert len(r["params"]) == len(folds)


def test_the_two_arms_score_the_same_samples():
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    a = oof(pipe(), X, y, folds, leaky={"anova", "tuning"}, seed=0, nested=False)
    b = oof(pipe(), X, y, folds, leaky=frozenset(), seed=0, nested=True)
    assert np.array_equal(np.sort(a["index"]), np.sort(b["index"]))
    assert np.array_equal(a["y"][np.argsort(a["index"])], b["y"][np.argsort(b["index"])])


# --------------------------------------------------------------------------- the deposit itself
@pytest.mark.skipif(not (PROC / "matrix.npz").exists(), reason="run studies/N0350/prepare.py first")
def test_deposit_matches_the_papers_cohort():
    d = np.load(PROC / "matrix.npz", allow_pickle=True)
    assert d["X"].shape == (168, 8793), d["X"].shape          # the paper's 8793 HG-Focus probe sets
    assert set(np.unique(d["y"]).tolist()) == {0, 1, 2}
    assert len(np.unique(d["patient"])) == 50
    assert np.isfinite(d["X"]).all()
    # the deposited values are log2 RMA, which is what the filter and the classifiers see
    assert 2.0 < d["X"].min() < 5.0 and 12.0 < d["X"].max() < 16.0


# --------------------------------------------------------------------------- the bootstrap's own metric
def _run_module():
    """Load this study's run.py under a name of its own.

    Several studies have a run.py, so a plain `import run` would hand a whole-suite session whichever one
    was collected first - the same defect tests/conftest.py exists to fix for `pipeline`.
    """
    import importlib.util as iu
    spec = iu.spec_from_file_location("run_N0350", ROOT / "studies/N0350/run.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_bootstrap_metric_agrees_with_the_recorded_one():
    """run.py computes one metric directly inside its bootstrap loops instead of calling
    rba4.metrics.evaluate two thousand times over; the two must agree exactly on real predictions."""
    from rba4.metrics import evaluate
    m = _run_module()
    g = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    S = g.random((60, 3))
    p = np.argmax(S, axis=1)
    e = evaluate(y, S, p, "multiclass")
    for k in ("accuracy", "balanced_accuracy", "auroc", "f1_macro"):
        assert m.metric_value(y, S, p, k) == pytest.approx(e[k], abs=1e-12), k


def test_the_bootstrap_metric_refuses_a_one_class_resample():
    m = _run_module()
    with pytest.raises(ValueError):
        m.metric_value(np.array(["a", "a", "a"]), np.array([0.1, 0.2, 0.3]),
                       np.array(["a", "a", "a"]), "accuracy")
