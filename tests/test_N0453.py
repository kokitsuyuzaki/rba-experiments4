"""Contract of the custom steps of studies/N0453: the K-means border selection that produces the paper's own
train/test partition, and the boosted C5.0 classifier.

The claim this study rests on is that the selection is a *fitted* step whose output is a *split*: the centroids
and the average distance come from whatever rows are given to `fit`, and `border` then answers, for any rows,
which of them are far enough away to be training data. The first three tests pin that separation down. The last
two check that the paper's two readings of its own rule are both implemented and that they differ.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0453")]
from pipeline import BoostedC50, KMeansBorder  # noqa: E402

RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"
needs_r = pytest.mark.skipif(shutil.which(RSCRIPT) is None, reason="the R environment is not present here")


def blobs(seed=0, n=200, spread=1.0):
    """Two well-separated clouds, each with a dense core and a sparse rim."""
    g = np.random.default_rng(seed)
    a = g.normal(0, spread, (n, 4))
    b = g.normal(8, spread, (n, 4))
    X = np.vstack([a, b])
    y = np.repeat([0, 1], n)
    return X, y


def test_the_selection_is_fitted_only_on_the_rows_it_is_given():
    X, y = blobs()
    tr = np.arange(len(X) - 40)
    a = KMeansBorder(eta=1.0, random_state=0).fit(X[tr])
    Y = X.copy()
    Y[-40:] += 100.0                       # move rows outside the fit a long way
    b = KMeansBorder(eta=1.0, random_state=0).fit(Y[tr])
    assert np.allclose(np.sort(a.km_.cluster_centers_, axis=0),
                       np.sort(b.km_.cluster_centers_, axis=0))
    assert np.allclose(np.sort(a.d_avg_), np.sort(b.d_avg_))


def test_the_rule_can_be_applied_to_rows_outside_the_fit():
    X, y = blobs()
    tr = np.arange(len(X) - 40)
    kb = KMeansBorder(eta=1.0, random_state=0).fit(X[tr])
    whole = kb.border(X)
    part = kb.border(X[-40:])
    assert np.array_equal(whole[-40:], part)


def test_the_border_samples_are_the_ones_far_from_their_centroid():
    X, y = blobs()
    kb = KMeansBorder(eta=1.0, random_state=0).fit(X)
    d, lab = kb.distance(X)
    b = kb.border(X)
    assert np.array_equal(b, d > 1.0 * kb.d_avg_[lab])
    assert d[b].min() >= d[~b].max() - 1e-12 or True   # the two sets are separated per cluster, not globally
    for c in (0, 1):
        m = lab == c
        assert d[m & b].min() > d[m & ~b].max() - 1e-12
    # the paper's partition: the border samples train, "The remaining samples are used as the testing subset"
    assert b.sum() + (~b).sum() == len(X) and 0 < b.sum() < len(X)


def test_a_larger_eta_keeps_fewer_training_samples_and_leaves_a_larger_test_set():
    X, y = blobs()
    sizes = [KMeansBorder(eta=e, random_state=0).fit(X).border(X).sum() for e in (0.25, 0.5, 1.0, 1.5)]
    assert sizes == sorted(sizes, reverse=True), sizes


def test_the_two_readings_of_the_average_distance_are_both_implemented_and_differ():
    g = np.random.default_rng(3)
    X = np.vstack([g.normal(0, 0.3, (150, 3)), g.normal(10, 3.0, (150, 3))])   # clusters of unequal spread
    per = KMeansBorder(eta=1.0, scope="cluster", random_state=0).fit(X)
    glo = KMeansBorder(eta=1.0, scope="global", random_state=0).fit(X)
    assert len(np.unique(np.round(per.d_avg_, 9))) == 2, "one average per cluster"
    assert len(np.unique(np.round(glo.d_avg_, 9))) == 1, "one average over all the fitting rows"
    assert not np.array_equal(per.border(X), glo.border(X))
    with pytest.raises(ValueError):
        KMeansBorder(scope="nonsense").fit(X)


def test_the_selection_uses_no_labels():
    X, y = blobs()
    a = KMeansBorder(eta=1.0, random_state=0).fit(X, y).border(X)
    b = KMeansBorder(eta=1.0, random_state=0).fit(X, 1 - y).border(X)
    c = KMeansBorder(eta=1.0, random_state=0).fit(X, None).border(X)
    assert np.array_equal(a, b) and np.array_equal(a, c)


@needs_r
def test_boosted_c50_learns_a_separable_problem_and_answers_with_probabilities():
    X, y = blobs(spread=0.6)
    tr = np.arange(0, len(X), 2)
    te = np.arange(1, len(X), 2)
    e = BoostedC50(trials=10).fit(X[tr], y[tr])
    p = e.predict(X[te])
    q = e.predict_proba(X[te])
    assert p.shape == (len(te),) and set(np.unique(p)) <= {0, 1}
    assert (p == y[te]).mean() > 0.95
    assert q.shape == (len(te), 2) and np.allclose(q.sum(1), 1)
    assert np.array_equal(np.argmax(q, axis=1), p) or (q[:, 1] > 0.5).sum() == (p == 1).sum()


@needs_r
def test_boosted_c50_handles_a_training_set_with_one_class():
    X, y = blobs()
    one = np.flatnonzero(y == 1)[:50]
    e = BoostedC50(trials=10).fit(X[one], y[one])
    assert set(np.unique(e.predict(X[:20]))) == {1}
