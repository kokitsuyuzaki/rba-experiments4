"""Contract of the custom step of studies/P0798 (variance filter) and of the over-sampling leak it reports."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from imblearn.over_sampling import RandomOverSampler                      # noqa: E402
from sklearn.ensemble import RandomForestClassifier                       # noqa: E402
from sklearn.feature_selection import VarianceThreshold                   # noqa: E402
from rba4 import Pipe, Stage, Oversample, splits, transform_fold          # noqa: E402

# every study folder has its own pipeline.py, so load this one under a name of its own
import importlib.util                                                     # noqa: E402
_spec = importlib.util.spec_from_file_location("p0798_pipeline", ROOT / "studies/P0798/pipeline.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
VarThresh = _m.VarThresh


def fingerprints(n=200, p=40, seed=0, minority=20):
    """Binary columns with a wide range of marginal frequencies, and a rare positive class."""
    g = np.random.default_rng(seed)
    freq = np.linspace(0.001, 0.5, p)
    X = (g.random((n, p)) < freq).astype(float)
    y = np.zeros(n, int); y[g.choice(n, minority, replace=False)] = 1
    return X, y


def test_varthresh_is_sklearns_variance_threshold():
    X, y = fingerprints()
    v = VarThresh(0.01).fit(X, y)
    assert np.array_equal(v.get_support(), VarianceThreshold(0.01).fit(X).get_support())
    assert v.transform(X).shape == (len(X), int(v.get_support().sum()))
    # a column of variance exactly at the threshold is dropped, as sklearn's strict inequality does
    Z = np.zeros((100, 2)); Z[:50, 0] = 1.0                      # variance 0.25
    assert list(VarThresh(0.25, min_k=0).fit(Z).get_support()) == [False, False]
    assert list(VarThresh(0.2, min_k=0).fit(Z).get_support()) == [True, False]
    assert not VarThresh(0.01).fit(X, y).fallback_


def test_varthresh_keeps_the_pipeline_runnable_when_everything_is_constant():
    X = np.tile(np.arange(5, dtype=float), (30, 1))              # every column constant
    v = VarThresh(0.01, min_k=2).fit(X)
    assert v.get_support().sum() == 2 and v.fallback_
    with pytest.raises(ValueError):                              # sklearn itself refuses this fold
        VarianceThreshold(0.01).fit(X)


def test_varthresh_fitted_in_a_fold_can_differ_from_the_global_fit():
    X, y = fingerprints(seed=3)
    tr, te = splits(y, "stratified", 5, 0)[0]
    g = VarThresh(0.01).fit(X).get_support()
    f = VarThresh(0.01).fit(X[tr], y[tr]).get_support()
    assert not np.array_equal(g, f), "the rare columns are exactly the ones whose variance moves with the rows"


def test_leaky_oversampler_puts_copies_of_held_out_rows_into_training():
    """The paper over-samples before cutting the folds; a validation compound's duplicate stays in training."""
    X, y = fingerprints(seed=1, minority=12)
    X[:, 0] = np.arange(len(y))                                  # column 0 carries the row identity
    pipe = Pipe([Stage("over", Oversample(RandomOverSampler(sampling_strategy="not majority")),
                       kind="resample", leak="L5")], RandomForestClassifier(random_state=0))
    tr, te = splits(y, "stratified", 5, 0)[0]
    minority_te = [i for i in te if y[i] == 1]
    assert minority_te, "the fixture must leave a minority row in the test fold"

    Xtr_leak, ytr_leak, Xte, _ = transform_fold(pipe, X, y, tr, te, leaky={"over"}, seed=0)
    Xtr_ok, ytr_ok, Xte2, _ = transform_fold(pipe, X, y, tr, te, leaky=set(), seed=0)

    # both conditions score exactly the held-out rows, and only those
    assert np.array_equal(Xte[:, 0], X[te, 0]) and np.array_equal(Xte2[:, 0], X[te, 0])
    # the corrected condition never has a training row whose identity is in the test fold
    assert not (set(Xtr_ok[:, 0].astype(int)) & set(te.tolist()))
    # the leaky one does
    assert set(Xtr_leak[:, 0].astype(int)) & set(minority_te), "a duplicate of a held-out minority row must leak"
    assert ytr_leak.sum() > y[tr].sum() and ytr_ok.sum() > y[tr].sum()   # both actually over-sample


def test_both_conditions_balance_the_training_classes():
    X, y = fingerprints(seed=2, minority=25)
    pipe = Pipe([Stage("over", Oversample(RandomOverSampler(sampling_strategy="not majority")),
                       kind="resample", leak="L5")], RandomForestClassifier(random_state=0))
    tr, te = splits(y, "stratified", 5, 1)[0]
    for leaky in (set(), {"over"}):
        _, ytr, _, _ = transform_fold(pipe, X, y, tr, te, leaky=leaky, seed=1)
        a, b = (ytr == 0).sum(), (ytr == 1).sum()
        assert abs(a - b) / max(a, b) < 0.25, (leaky, a, b)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_variance_filter_then_oversampler_order_is_preserved(seed):
    X, y = fingerprints(seed=seed)
    pipe = Pipe([Stage("var", VarThresh(0.01), leak="L2"),
                 Stage("over", Oversample(RandomOverSampler(sampling_strategy="not majority")),
                       kind="resample", leak="L5")], RandomForestClassifier(random_state=0))
    tr, te = splits(y, "stratified", 5, seed)[0]
    Xtr, ytr, Xte, fitted = transform_fold(pipe, X, y, tr, te, leaky=set(), seed=seed)
    mask = dict(fitted)["var"].get_support()
    assert Xtr.shape[1] == Xte.shape[1] == mask.sum()
    assert np.array_equal(Xte, X[te][:, mask])
    assert len(Xtr) == len(ytr) > len(tr)
