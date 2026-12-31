"""studies/N0208 adds four fitted steps of its own.

Two of them carry the whole audit: ComBatKeep, which passes the batch code through so that the harmonisation
can be fitted on one set of rows and applied to another, and DEGSelect, which must look only at the paper's
training series (GSE32863) whatever else a condition changes.  Both memoise their fitted state on a digest of
the rows, the labels and the parameters, so the cache keys are pinned here as well: a collision between two
row sets, or between two selector kinds, would silently swap one condition's fit for another's.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0208"))

from rba4.steps import ComBat
from pipeline import ComBatKeep, DEGSelect, Selector, Model, _importance


def toy(seed=0, nb=3, per=40, p=60, signal_batch=None, lfc=3.0):
    """Batches with location and scale shifts; the class signal is confined to `signal_batch` if given."""
    g = np.random.default_rng(seed)
    b = np.repeat(np.arange(nb), per).astype(float)
    y = np.tile([0, 1], len(b) // 2)
    X = g.normal(0, 1, (len(b), p))
    hot = np.arange(5)
    for k in range(nb):
        m = b == k
        if signal_batch is None or k == signal_batch:
            X[np.ix_(m & (y == 1), hot)] += lfc
        X[m] = X[m] * (1 + 0.4 * k) + 2.0 * k
    return np.hstack([b[:, None], X]), y, b, hot


def test_combatkeep_passes_the_batch_code_through_and_matches_plain_combat():
    X, y, b, _ = toy()
    k = ComBatKeep().fit(X, y).transform(X)
    c = ComBat().fit(X, y).transform(X)
    assert k.shape == (X.shape[0], X.shape[1])
    assert np.array_equal(k[:, 0], X[:, 0])
    assert np.allclose(k[:, 1:], c)


def test_combat_cache_is_keyed_on_the_rows_it_was_fitted_to():
    """Two different fitting row sets must not share a fit, and refitting the first must restore it."""
    X, y, b, _ = toy()
    tr1 = np.flatnonzero(b <= 1)
    tr2 = np.flatnonzero(b >= 1)
    a1 = ComBatKeep().fit(X[tr1]).alpha_.copy()
    a2 = ComBatKeep().fit(X[tr2]).alpha_.copy()
    assert not np.allclose(a1, a2)
    assert np.allclose(ComBatKeep().fit(X[tr1]).alpha_, a1)


def test_degselect_reads_only_the_training_series():
    """A signal confined to a non-training batch must not produce differentially expressed genes."""
    X, y, b, hot = toy(signal_batch=0)
    d = DEGSelect(train_batch=0.0, min_k=1).fit(X, y)
    assert set(np.flatnonzero(d.mask_)) == set(hot), "the planted genes are the DEGs when batch 0 trains"

    d2 = DEGSelect(train_batch=2.0, min_k=1).fit(X, y)
    assert not set(np.flatnonzero(d2.mask_)) & set(hot), "batch 2 carries no signal, so it must find none"


def test_degselect_drops_the_batch_column_from_its_output():
    X, y, b, hot = toy(signal_batch=0)
    d = DEGSelect(train_batch=0.0, min_k=1).fit(X, y)
    F = d.transform(X)
    assert F.shape[1] == d.mask_.sum()
    assert np.allclose(F, X[:, 1:][:, d.mask_])


def test_degselect_falls_back_to_the_best_p_values_when_nothing_passes():
    X, y, b, hot = toy(signal_batch=0, lfc=0.0)
    d = DEGSelect(train_batch=0.0, alpha=1e-12, min_k=7).fit(X, y)
    assert d.mask_.sum() == 7


def test_degselect_keeps_everything_when_a_fold_leaves_one_class():
    X, y, b, hot = toy(signal_batch=0)
    m = (b == 0) & (y == 1)
    d = DEGSelect(train_batch=0.0).fit(X[m], y[m])
    assert d.mask_.all()


def test_selector_recovers_a_planted_signal_and_is_keyed_on_its_kind():
    X, y, b, hot = toy(signal_batch=None, lfc=4.0)
    F = X[:, 1:]
    for kind in ("rf", "lasso", "ridge"):
        s = Selector(kind=kind, k=5).fit(F, y)
        # L1 logistic regression zeroes most coefficients, so the five it keeps can include ties at zero;
        # the requirement is that the planted genes dominate, not that no noise gene ever appears
        assert len(set(np.flatnonzero(s.mask_)) & set(hot)) >= 3, kind
        # the cached fit must be the one this kind would compute on its own, never another kind's
        # (liblinear is not bitwise repeatable, hence the tolerance)
        imp = _importance(kind, F, y, 0)
        assert np.allclose(s.imp_, imp, rtol=0.05, atol=5e-3), \
            f"{kind}: cached importances came from another fit"
        for other in ("rf", "lasso", "ridge"):
            if other != kind:
                assert not np.allclose(s.imp_, _importance(other, F, y, 0), rtol=0.05, atol=5e-3), \
                    f"{kind} and {other} must not share a cache entry"


def test_models_predict_two_column_probabilities_including_the_kernel_svm():
    X, y, b, hot = toy(lfc=4.0)
    F = X[:, 1:][:, hot]
    for kind in ("nb", "rf", "svm", "lda"):
        p = Model(kind=kind).fit(F, y).predict_proba(F)
        assert p.shape == (len(y), 2)
        assert np.allclose(p.sum(1), 1)
        assert ((p >= 0) & (p <= 1)).all()
