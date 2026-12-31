"""Contract of the custom steps of studies/N0080: the vectorised Cox screen, the z-score, the LASSO-Cox."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0080")]
from rba4 import Pipe, Stage, splits, transform_fold                        # noqa: E402
from pipeline import (CoxScreen, LassoCox, ZScoreImpute, cox_univariate)    # noqa: E402

warnings.filterwarnings("ignore")


def surv(n=90, p=8, seed=0, ties=True):
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, p))
    lp = 0.9 * X[:, 0] - 0.7 * X[:, 1]
    t = g.exponential(np.exp(-lp))
    if ties:
        t = np.round(t, 1) + 0.1                      # force tied event times
    e = (g.random(n) < 0.6).astype(int)
    return X, t, e, np.column_stack([t, e.astype(float)])


def test_cox_univariate_matches_lifelines():
    import pandas as pd
    from lifelines import CoxPHFitter
    X, t, e, _ = surv()
    b, se, p, hr = cox_univariate(X, t, e)
    for j in range(X.shape[1]):
        c = CoxPHFitter().fit(pd.DataFrame({"x": X[:, j], "T": t, "E": e}), "T", "E")
        # 2e-4 rather than machine precision: lifelines stops on its own step-size tolerance, while the
        # solver here iterates Newton to 1e-9, so the two differ in the fifth decimal of the coefficient.
        assert abs(b[j] - float(c.params_.iloc[0])) < 2e-4
        assert abs(hr[j] / float(c.summary["exp(coef)"].iloc[0]) - 1) < 2e-4
        assert abs(np.log10(p[j]) - np.log10(float(c.summary["p"].iloc[0]))) < 1e-3


def test_cox_univariate_constant_column_is_inert():
    X, t, e, _ = surv()
    X[:, 3] = 2.0
    b, se, p, hr = cox_univariate(X, t, e)
    assert b[3] == 0.0 and p[3] == 1.0


def test_zscore_uses_only_the_fitted_rows_and_imputes_with_their_median():
    X, *_ = surv(n=40, p=5)
    X[0, 2] = np.nan
    tr = np.arange(20)
    z = ZScoreImpute().fit(X[tr])
    col = X[tr, 2]
    assert np.isclose(z.med_[2], np.nanmedian(col))
    filled = np.where(np.isnan(col), z.med_[2], col)
    assert np.isclose(z.mu_[2], filled.mean()) and np.isclose(z.sd_[2], filled.std())
    out = z.transform(X)
    assert np.isfinite(out).all()
    assert np.isclose(out[tr, 2].mean(), 0, atol=1e-9)         # fitted rows are centred, the others are not


def test_screen_keeps_what_the_p_values_say_and_falls_back():
    X, t, e, y = surv(n=120, p=10)
    s = CoxScreen(alpha=0.05).fit(X, y)
    assert np.array_equal(s.get_support(), s.p_ < 0.05)
    assert s.transform(X).shape == (len(X), int(s.mask_.sum()))
    tiny = CoxScreen(alpha=1e-300, min_k=3).fit(X, y)
    assert tiny.fallback_ and tiny.mask_.sum() == 3


def test_lasso_cox_fixed_and_inner_penalty():
    X, t, e, y = surv(n=120, p=6)
    m = LassoCox(penalizer=0.05, lam_mode="fixed").fit(X, y)
    assert m.lam_ == 0.05
    assert set(m.sel_) <= set(range(X.shape[1])) and len(m.beta_) == len(m.sel_)
    r = m.predict(X)
    assert r.shape == (len(X),) and np.allclose(r, X[:, m.sel_] @ m.beta_)
    g = (0.02, 0.08, 0.3)
    mi = LassoCox(lam_mode="inner", lams=g, inner_k=3, random_state=0).fit(X, y)
    assert mi.lam_ in g and set(mi.inner_deviance_) == set(g)


def test_lasso_cox_empty_input_predicts_zero():
    X, t, e, y = surv(n=30, p=3)
    m = LassoCox().fit(X[:, :0], y)
    assert len(m.sel_) == 0 and np.allclose(m.predict(X[:, :0]), 0)


@pytest.mark.parametrize("leaky", [(), ("zscore",), ("zscore", "screen")])
def test_leaky_set_decides_which_rows_each_stage_sees(leaky):
    X, t, e, y = surv(n=80, p=12)
    p = Pipe([Stage("zscore", ZScoreImpute(), leak="L2"),
              Stage("screen", CoxScreen(alpha=0.2), leak="L1")], LassoCox())
    tr, te = splits(y[:, 1], "kfold", 4, 0)[0]
    Xtr, ytr, Xte, fitted = transform_fold(p, X, y, tr, te, frozenset(leaky), 0)
    z = dict(fitted)["zscore"]
    want = X if "zscore" in leaky else X[tr]
    assert np.allclose(z.mu_, want.mean(0))
    sc = dict(fitted)["screen"]
    ref = CoxScreen(alpha=0.2).fit(ZScoreImpute().fit(want).transform(X if "screen" in leaky else X[tr]),
                                  y if "screen" in leaky else y[tr])
    assert np.array_equal(sc.mask_, ref.mask_)
    assert len(Xtr) == len(tr) and len(Xte) == len(te) and len(ytr) == len(tr)
