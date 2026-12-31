"""N0223 — the pool stage must not see held-out rows unless the condition says it may.

The leak test is `test_in_fold_pool_ignores_held_out_rows`: with scope="fit" the stage's output must be a
function of the rows it was handed and nothing else, so scrambling every other row of the cohort may not
change one bit of its mask. The companion test shows the same scramble *does* change condition A's mask,
which is what makes the first test meaningful rather than vacuous.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies" / "N0223")]

from pipeline import Pool, CoxScreen, cox_score_p, km_surv, td_auc  # noqa: E402


def toy(seed=0, n=120, p=400, n_normal=30):
    """A cohort with a planted signal: the first 20 universe genes track the first 20 immune genes."""
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, p))
    universe = np.zeros(p, bool)
    universe[:200] = True
    immune = np.zeros(p, bool)
    immune[200:] = True
    shared = g.normal(size=(n, 20))
    X[:, :20] += 3 * shared
    X[:, 200:220] += 3 * shared
    aux_X = g.normal(size=(n_normal, p))
    aux_X[:, 200:] -= 4.0                      # make the immune genes differentially expressed
    aux_is_tumour = np.zeros(n_normal, bool)
    return X, universe, immune, aux_X, aux_is_tumour


def make(X, universe, immune, aux_X, aux_is_tumour, all_X, scope, de_scope):
    return Pool(universe=universe, immune=immune, aux_X=aux_X, aux_is_tumour=aux_is_tumour,
                all_X=all_X, scope=scope, de_scope=de_scope)


def test_in_fold_pool_ignores_held_out_rows():
    """scope='fit' must depend on the handed rows alone: the leak test."""
    X, uni, imm, aux, auxt, = toy()
    n = len(X)
    tr = np.arange(n // 2)
    te = np.arange(n // 2, n)

    honest = make(X, uni, imm, aux, auxt, X, "fit", "fit").fit(X[tr])

    scrambled = X.copy()
    g = np.random.default_rng(99)
    scrambled[te] = g.normal(size=(len(te), X.shape[1])) * 5 + 10
    honest_scrambled = make(scrambled, uni, imm, aux, auxt, scrambled, "fit", "fit").fit(scrambled[tr])

    assert np.array_equal(honest.get_support(), honest_scrambled.get_support()), \
        "the in-fold pool changed when only held-out rows changed, so it is reading them"
    assert honest.n_de_rows_ == len(tr) + len(aux)
    assert honest.n_corr_rows_ == len(tr)


def test_all_sample_pool_does_see_held_out_rows():
    """The same scramble must move condition A, otherwise the leak test above proves nothing."""
    X, uni, imm, aux, auxt = toy()
    n = len(X)
    tr = np.arange(n // 2)
    te = np.arange(n // 2, n)

    leaky = make(X, uni, imm, aux, auxt, X, "all", "all").fit(X[tr])

    scrambled = X.copy()
    g = np.random.default_rng(99)
    scrambled[te] = g.normal(size=(len(te), X.shape[1])) * 5 + 10
    leaky_scrambled = make(scrambled, uni, imm, aux, auxt, scrambled, "all", "all").fit(scrambled[tr])

    assert not np.array_equal(leaky.get_support(), leaky_scrambled.get_support()), \
        "the all-sample pool did not move when held-out rows changed"
    assert leaky.n_corr_rows_ == n


def test_scopes_are_independent():
    """C_de and C_corr must each differ from both A and B in the sample counts they used."""
    X, uni, imm, aux, auxt = toy()
    tr = np.arange(len(X) // 2)
    a = make(X, uni, imm, aux, auxt, X, "all", "all").fit(X[tr])
    b = make(X, uni, imm, aux, auxt, X, "fit", "fit").fit(X[tr])
    c_de = make(X, uni, imm, aux, auxt, X, "all", "fit").fit(X[tr])      # DE in fold, CORR on all
    c_corr = make(X, uni, imm, aux, auxt, X, "fit", "all").fit(X[tr])    # DE on all, CORR in fold
    assert a.n_de_rows_ == len(X) + len(aux) and a.n_corr_rows_ == len(X)
    assert b.n_de_rows_ == len(tr) + len(aux) and b.n_corr_rows_ == len(tr)
    assert c_de.n_de_rows_ == len(tr) + len(aux) and c_de.n_corr_rows_ == len(X)
    assert c_corr.n_de_rows_ == len(X) + len(aux) and c_corr.n_corr_rows_ == len(tr)


def test_pool_finds_the_planted_partners():
    X, uni, imm, aux, auxt = toy()
    m = make(X, uni, imm, aux, auxt, X, "all", "all").fit(X)
    kept = np.flatnonzero(m.get_support())
    assert m.n_de_immune_ > 0, "the differential-expression step found no immune genes"
    assert set(range(20)).issubset(set(kept.tolist())), "the planted correlated genes were not kept"
    assert kept.max() < 200, "the pool kept a gene outside the universe"


def test_cox_score_matches_lifelines():
    """The vectorised score test must agree with a fitted Cox model on which genes pass p < 0.05."""
    pd = pytest.importorskip("pandas")
    lifelines = pytest.importorskip("lifelines")
    g = np.random.default_rng(3)
    n = 150
    x = g.normal(size=(n, 6))
    risk = 1.2 * x[:, 0] - 0.9 * x[:, 1]
    t = g.exponential(np.exp(-risk))
    e = (g.random(n) < 0.6).astype(int)
    p_fast = cox_score_p(x, t, e)
    p_slow = []
    for j in range(x.shape[1]):
        f = lifelines.CoxPHFitter().fit(pd.DataFrame({"x": x[:, j], "T": t, "E": e}), "T", "E")
        p_slow.append(float(f.summary.loc["x", "p"]))
    p_slow = np.asarray(p_slow)
    assert np.array_equal(p_fast < 0.05, p_slow < 0.05), f"{p_fast} vs {p_slow}"
    assert np.allclose(np.log10(p_fast + 1e-300), np.log10(p_slow + 1e-300), atol=0.6)


def test_cox_screen_keeps_at_least_min_k():
    g = np.random.default_rng(5)
    X = g.normal(size=(80, 50))
    y = np.column_stack([g.exponential(size=80), (g.random(80) < 0.2).astype(float)])
    s = CoxScreen(alpha=1e-12, min_k=3).fit(X, y)
    assert s.get_support().sum() == 3, "the screen must never hand the model an empty matrix"


def test_km_survival():
    t = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    e = np.ones(10)
    assert km_surv(t, e, 0.5) == pytest.approx(1.0)
    assert km_surv(t, e, 10.0) == pytest.approx(0.0)
    assert km_surv(t, e, 5.0) == pytest.approx(0.5)
    # censoring before the horizon removes a subject from the risk set without counting as an event
    t2 = np.array([1.0, 2, 3, 4, 5])
    assert km_surv(t2, np.array([0, 1, 1, 1, 1]), 3.0) == pytest.approx(0.5)


def test_td_auc_matches_plain_roc_without_censoring():
    """With no censoring before the horizon, the cumulative/dynamic AUC is the ROC AUC of (T <= t)."""
    roc = pytest.importorskip("sklearn.metrics").roc_auc_score
    g = np.random.default_rng(11)
    for trial in range(10):
        n = 60
        t = g.uniform(1, 20, n)
        e = np.ones(n)
        marker = -t + g.normal(scale=4.0, size=n)      # correlated with the outcome, not perfectly
        for at in (6.0, 10.0, 14.0):
            lab = (t <= at).astype(int)
            if lab.min() == lab.max():
                continue
            assert td_auc(t, e, marker, at) == pytest.approx(roc(lab, marker), abs=0.02), \
                f"trial {trial} at {at}"


def test_td_auc_extremes():
    t = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    e = np.ones(10)
    assert td_auc(t, e, -t, 5.0) == pytest.approx(1.0, abs=1e-9), "a perfect marker must give exactly 1"
    assert td_auc(t, e, t, 5.0) == pytest.approx(0.0, abs=1e-9), "a perfectly inverted marker must give 0"
    assert np.isnan(td_auc(t, e, np.ones(10), 5.0)), "a constant marker has no ROC curve"


def test_metrics_tsv_carries_the_papers_own_statistic():
    """plan section 10 aggregates out of the metrics TSV, so the paper's metric has to be in it."""
    pd = pytest.importorskip("pandas")
    f = ROOT / "results/reproduction/N0223_metrics.tsv"
    if not f.exists():
        pytest.skip("run studies/N0223/run.py first")
    t = pd.read_csv(f, sep="\t")
    assert {"cindex", "td_auc_3y"}.issubset(set(t.metric)), \
        "the C-index alone is not the statistic this paper reported"
    for m in ("cindex", "td_auc_3y"):
        for c in ("A", "B"):
            n = len(t[(t.metric == m) & (t.condition == c)])
            assert n == 20, f"{m}/{c}: {n} rows, expected one per repetition"
    assert t[t.metric == "td_auc_3y"].value.between(0, 1).all()


def test_predictions_file_covers_the_same_samples_in_A_and_B():
    """A and B must score identical samples in every split, or the paired interval is meaningless."""
    pd = pytest.importorskip("pandas")
    f = ROOT / "results/predictions/N0223.tsv.gz"
    if not f.exists():
        pytest.skip("run studies/N0223/run.py first")
    d = pd.read_csv(f, sep="\t")
    assert {"A", "B"}.issubset(set(d.condition.unique()))
    for seed, grp in d[d.condition.isin(["A", "B"])].groupby("seed"):
        a = set(grp[grp.condition == "A"]["sample"])
        b = set(grp[grp.condition == "B"]["sample"])
        assert a == b, f"split {seed}: A scored {len(a)} samples, B scored {len(b)}"
