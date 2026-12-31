"""Contract of the custom steps of studies/P0085 (imputation, ComBat, variance filter, SHAP selection,
heterogeneous voting ensemble), and a smoke test of the whole stage chain under conditions A and B."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/P0085")]
from rba4 import Pipe, Stage, oof, splits, transform_fold, evaluate          # noqa: E402
from rba4.steps import Oversample                                            # noqa: E402
from pipeline import (Impute, ComBatKeep, VarTop, DropBatch, ShapSelect, FixedGenes, HeteroEnsemble,
                      build_model, SMOTE_K)                                  # noqa: E402


def toy(n=90, p=40, seed=0, missing=20):
    """Three classes over three batches, with batch offsets and scalings and a few missing values.
    Column 0 is the batch code, as every stage of this study expects."""
    g = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    b = np.tile([0, 1, 2], n // 3)
    X = g.normal(size=(n, p))
    X[:, :5] += y[:, None] * 2.0                              # class signal in the first five genes
    X += b[:, None] * np.linspace(1, 4, p)                     # additive batch effect
    X *= (1 + 0.5 * b)[:, None]                                # multiplicative batch effect
    M = np.column_stack([b.astype(float), X])
    i = g.integers(0, n, missing)
    j = g.integers(1, p + 1, missing)
    M[i, j] = np.nan
    return M, y


def test_impute_uses_only_the_fitting_rows_and_keeps_the_batch_column():
    M, y = toy()
    tr = np.arange(0, 60)
    out = Impute().fit(M[tr]).transform(M)
    assert np.array_equal(out[:, 0], M[:, 0]) and np.isfinite(out).all()
    want = np.nanmedian(M[tr][:, 1:], axis=0)
    i, j = np.where(~np.isfinite(M[:, 1:]))
    assert np.allclose(out[i, j + 1], want[j])


def test_vartop_ranks_on_the_fitting_rows_only():
    M, y = toy()
    M = Impute().fit(M).transform(M)
    tr = np.arange(0, 45)
    v = VarTop(10).fit(M[tr])
    assert v.get_support().sum() == 10
    assert set(np.flatnonzero(v.get_support())) == set(np.sort(np.argsort(-M[tr][:, 1:].var(0, ddof=1))[:10]))
    assert v.transform(M).shape == (len(M), 11) and np.array_equal(v.transform(M)[:, 0], M[:, 0])


def test_combat_removes_batch_location_and_scale_and_keeps_the_batch_column():
    M, y = toy(missing=0)
    out = ComBatKeep().fit(M).transform(M)
    assert np.array_equal(out[:, 0], M[:, 0])
    before = [np.abs(M[M[:, 0] == k, 1:].mean(0) - M[:, 1:].mean(0)).mean() for k in (0, 1, 2)]
    after = [np.abs(out[out[:, 0] == k, 1:].mean(0) - out[:, 1:].mean(0)).mean() for k in (0, 1, 2)]
    assert max(after) < 0.1 * max(before)
    sd = [out[out[:, 0] == k, 1:].std(0).mean() for k in (0, 1, 2)]
    assert max(sd) / min(sd) < 1.5, "the multiplicative batch effect must be largely gone"


def test_combat_fitted_on_training_rows_transfers_to_held_out_rows_of_the_same_batches():
    M, y = toy(missing=0)
    tr, te = splits(y, "stratified", 3, 0)[0]
    cb = ComBatKeep().fit(M[tr])
    out = cb.transform(M)
    g = [np.abs(out[te][out[te][:, 0] == k, 1:].mean(0) - out[tr][:, 1:].mean(0)).mean() for k in (0, 1, 2)]
    raw = [np.abs(M[te][M[te][:, 0] == k, 1:].mean(0) - M[tr][:, 1:].mean(0)).mean() for k in (0, 1, 2)]
    assert max(g) < max(raw)


def test_shap_select_picks_the_informative_genes_and_keeps_importance_order():
    M, y = toy(n=120, p=30, missing=0)
    s = ShapSelect(k=8, n_explain=60, random_state=0).fit(M[:, 1:], y)
    assert s.get_support().sum() == 8
    assert len(set(np.flatnonzero(s.get_support())) & set(range(5))) >= 4
    imp = s.importance_[s.idx_]
    assert np.all(np.diff(imp) <= 1e-12), "transform keeps the released code's importance order"
    assert s.transform(M[:, 1:]).shape == (len(M), 8)


def test_fixed_genes_is_never_refitted():
    M, y = toy(missing=0)
    f = FixedGenes([3, 7, 11], n_features=M.shape[1] - 1)
    a = f.fit(M[:40, 1:], y[:40]).transform(M[:, 1:])
    b = f.fit(M[:, 1:], y).transform(M[:, 1:])
    assert np.array_equal(a, b) and np.array_equal(a, M[:, 1:][:, [3, 7, 11]])
    assert f.get_support().sum() == 3


def test_soft_voting_is_the_mean_of_the_five_base_models():
    M, y = toy(n=60, p=12, missing=0)
    X = StandardScaler().fit_transform(M[:, 1:])
    svm = dict(C=1.0, kernel="rbf", gamma="auto")
    e = HeteroEnsemble(mode="soft", random_state=0, svm_params=svm).fit(X, y)
    want = np.mean([build_model(n, random_state=0, params=svm if n == "SVM" else None).fit(X, y)
                    .predict_proba(X) for n in ["XGB", "LGBM", "RF", "CatBoost", "SVM"]], axis=0)
    assert np.allclose(e.predict_proba(X), want)
    assert np.array_equal(e.predict(X), np.argmax(want, axis=1))


def test_pareto_weights_come_from_the_training_rows_only_and_are_in_range():
    M, y = toy(n=60, p=12, missing=0)
    X = StandardScaler().fit_transform(M[:, 1:])
    e = HeteroEnsemble(mode="pareto", random_state=0, n_trials=12,
                       svm_params=dict(C=1.0, kernel="rbf", gamma="auto")).fit(X, y)
    assert set(e.w_) == {"XGB", "LGBM", "RF", "CatBoost", "SVM"}
    assert all(0.1 <= v <= 5.0 for v in e.w_.values()) and e.w_["RF"] <= 3.0
    assert e.predict_proba(X).shape == (len(X), 3)


def chain(mode="soft"):
    svm = dict(C=1.0, kernel="rbf", gamma="auto")
    return Pipe([Stage("impute", Impute(), leak="L2"),
                 Stage("combat1", ComBatKeep(), leak="L2"),
                 Stage("vartop", VarTop(20), leak="L2"),
                 Stage("combat2", ComBatKeep(), leak="L2"),
                 Stage("drop", DropBatch()),
                 Stage("shap", ShapSelect(8, n_explain=40), leak="L1"),
                 Stage("scale", StandardScaler()),
                 Stage("smote", Oversample(SMOTE(k_neighbors=SMOTE_K)), kind="resample")],
                HeteroEnsemble(mode=mode, svm_params=svm))


def test_the_chain_runs_under_A_and_B_and_B_never_sees_the_held_out_rows():
    M, y = toy(n=90, p=40)
    folds = splits(y, "stratified", 3, 0)
    for leaky in (("impute", "combat1", "vartop", "combat2", "shap"), ()):
        r = oof(chain(), M, y, folds, leaky, seed=0, nested=False, n_jobs=3)
        assert len(r["y"]) == len(y) and sorted(r["index"]) == list(range(len(y)))
        assert np.asarray(r["score"]).shape == (len(y), 3)
        assert 0.0 <= evaluate(r["y"], r["score"], r["pred"], "multiclass")["f1_macro"] <= 1.0
    tr, te = folds[0]
    _, _, _, fitted = transform_fold(chain(), M, y, tr, te, leaky=set())
    f = dict(fitted)
    # every corrected stage must be reproducible from the training rows alone
    want = Impute().fit(M[tr])
    assert np.allclose(f["impute"].med_, want.med_)
    Z = want.transform(M)
    Z = ComBatKeep().fit(Z[tr]).transform(Z)
    assert np.array_equal(f["vartop"].get_support(), VarTop(20).fit(Z[tr]).get_support())


def test_smote_rows_never_reach_the_test_set():
    M, y = toy(n=90, p=40, missing=0)
    tr, te = splits(y, "stratified", 3, 0)[0]
    Xtr, ytr, Xte, _ = transform_fold(chain(), M, y, tr, te, leaky=set())
    assert len(Xte) == len(te)
    assert len(Xtr) == len(ytr) >= len(tr)
    assert np.bincount(ytr).min() == np.bincount(ytr).max(), "SMOTE balances the training rows"


@pytest.mark.parametrize("seed", [0, 1])
def test_f1_macro_scorer_matches_sklearn(seed):
    from pipeline import f1_macro_scorer
    g = np.random.default_rng(seed)
    y = g.integers(0, 3, 60)
    s = g.random((60, 3))
    assert f1_macro_scorer(y, s) == pytest.approx(
        f1_score(y, np.argmax(s, axis=1), average="macro", zero_division=0))
