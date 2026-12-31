import sys, numpy as np, pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rba4
from rba4 import *
from rba4.core import tune, set_params
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

def data(n=60, p=300, seed=0, imb=False):
    r = np.random.default_rng(seed); y = np.arange(n) % (4 if imb else 2); y = (y == 0).astype(int) if imb else y
    return r.normal(size=(n, p)), y
def pipe(smote=False):
    st = [Stage("scale", StandardScaler(), leak="L2"), Stage("sel", Select(k=10), leak="L1"), Stage("pca", ProjPCA(3), leak="L3")]
    if smote: st.append(Stage("smote", Oversample(SMOTE(k_neighbors=3)), "resample", "L5"))
    return Pipe(st, LogisticRegression())
class Spy(BaseEstimator, TransformerMixin):
    seen = []
    def fit(self, X, y): Spy.seen.append(X[:, 0].astype(int).tolist()); return self
    def transform(self, X): return X

@pytest.mark.parametrize("scheme", ["loo", "stratified", "kfold", "holdout"])
def test_1_disjoint_and_complete(scheme):
    _, y = data()
    fs = splits(y, scheme, 5, 1)
    assert all(not set(a) & set(b) for a, b in fs)
    if scheme != "holdout": assert sorted(np.concatenate([b for _, b in fs])) == list(range(len(y)))

def test_2_and_5_fit_rows():
    X, y = data(); X[:, 0] = np.arange(len(y)); fs = splits(y, "stratified", 5, 0)
    p = Pipe([Stage("spy", Spy(), leak="L2")], LogisticRegression(), {"est__C": [.1, 1]}, lambda t, s: np.mean((s > .5) == t), 3)
    for tr, te in fs:
        Spy.seen = []; oof(p, X, y, [(tr, te)], ())
        assert len(Spy.seen) == 2 * 3 + 1                                # refitted in each inner fold and once on the outer training set
        assert all(not set(s) & set(te) for s in Spy.seen)
        assert all(len(s) < len(tr) for s in Spy.seen[:-1]) and sorted(Spy.seen[-1]) == sorted(tr)
        Spy.seen = []; oof(p, X, y, [(tr, te)], ("spy",)); assert all(len(s) == len(y) for s in Spy.seen)

@pytest.mark.parametrize("smote", [False, True])
def test_3_4_heldout_labels_and_inputs_do_not_reach_B(smote):
    X, y = data(imb=smote); tr, te = splits(y, "stratified", 5, 0)[0]
    X2, y2 = X.copy(), y.copy(); y2[te] = 1 - y2[te]; X3 = X.copy(); X3[te] += 100
    f = lambda X, y, l=(): transform_fold(pipe(smote), X, y, tr, te, frozenset(l), 0)
    a, b, c = f(X, y), f(X, y2), f(X3, y)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2]) and np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])
    for (_, s), (_, t) in zip(a[3], c[3]):
        for k in ("mean_", "mask_", "V_"):
            if hasattr(s, k): assert np.array_equal(getattr(s, k), getattr(t, k))
    assert not np.array_equal(f(X, y, ["sel"])[0], f(X, y2, ["sel"])[0])   # the leaky arm does react
    r1, r2 = oof(pipe(smote), X, y, [(tr, te)]), oof(pipe(smote), X, y2, [(tr, te)]); assert np.array_equal(r1["score"], r2["score"])

def test_6_synthetic_rows_in_B_descend_from_training_rows():
    X, y = data(imb=True, p=5); tr, te = splits(y, "stratified", 5, 0)[0]
    Xtr, ytr, _, _ = transform_fold(Pipe([Stage("s", Oversample(), "resample", "L5")], None), X, y, tr, te)
    held = {tuple(v) for v in X[te]}; assert len(Xtr) > len(tr) and not any(tuple(v) in held for v in Xtr)
    Xl, _, _, _ = transform_fold(Pipe([Stage("s", Oversample(), "resample", "L5")], None), X, y, tr, te, frozenset(["s"]))
    assert any(tuple(v) in held for v in Xl)

def test_7_8_same_samples_and_reproducible():
    X, y = data(); p = pipe(); p.est = RandomForestClassifier(20)
    r = run_conditions(p, X, y, "stratified", 5, range(2), n_jobs=2); q = run_conditions(p, X, y, "stratified", 5, range(2), n_jobs=1)
    for s in range(2):
        g = [x for x in r if x["seed"] == s]; assert all(np.array_equal(g[0]["index"], x["index"]) for x in g)
    assert all(np.array_equal(a["score"], b["score"]) for a, b in zip(r, q))
    assert {x["condition"] for x in r} == {"A", "B", "C_scale", "C_sel", "C_pca", "K_scale", "K_sel", "K_pca"}

def test_A_equals_preprocessing_once():
    X, y = data(); Z = StandardScaler().fit_transform(X); Z = Select(k=10).fit(Z, y).transform(Z); Z = ProjPCA(3).fit(Z).transform(Z)
    fs = splits(y, "stratified", 5, 0); a = oof(pipe(), X, y, fs, ("scale", "sel", "pca")); b = oof(Pipe([], LogisticRegression()), Z, y, fs)
    assert np.allclose(a["score"], b["score"])

def test_projections_recover_training_scores():
    r = np.random.default_rng(0); T = np.einsum("ir,jr,kr->ijk", r.random((20, 3)), r.random((15, 3)), r.random((8, 3))) + .01 * r.random((20, 15, 8))
    t = Tucker((3, 3, 3)).fit(T); assert np.allclose(t.transform(T), t.fit_scores_, atol=1e-6)
    c = CP(3).fit(T); assert np.allclose(c.transform(T), c.F_[0], atol=2e-2 * np.abs(c.F_[0]).max())
    X = T[:, :, 0]; P = ProjPCA(3).fit(X); u, d, _ = np.linalg.svd(X - X.mean(0), full_matrices=False); assert np.allclose(np.abs(P.transform(X)), np.abs(u[:, :3] * d[:3]))
    N = ProjNMF(3, 3000).fit(X); assert np.abs(N.transform(X) @ N.H_ - X).mean() < .05

def test_combat_removes_shift_and_matches_unseen_rule():
    r = np.random.default_rng(0); b = np.repeat([0, 1], 30); D = r.normal(size=(60, 50)) + b[:, None] * 3; X = np.c_[b, D]
    Z = ComBat().fit(X).transform(X); assert np.abs(Z[b == 0].mean(0) - Z[b == 1].mean(0)).mean() < .15
    with pytest.raises(AssertionError): ComBat().fit(X[b == 0]).transform(X)


def test_record_returns_only_the_rows_it_wrote(tmp_path, monkeypatch):
    """Appending a second dataset must not hand the caller the first one as well.

    Two studies averaged across their datasets because the old record() returned the merged file, so this is
    pinned: the return value covers one dataset, while the file on disk accumulates both.
    """
    import pandas as pd
    from rba4 import metrics as M

    monkeypatch.setattr(M, "ROOT", tmp_path)
    import numpy as np
    runs = [dict(condition=c, seed=0, fold=0, index=np.arange(4), y=np.array([0, 1, 0, 1]),
                 score=np.array(sc), pred=np.array([0, 1, 0, 1]))
            for c, sc in (("A", [.1, .9, .2, .8]), ("B", [.4, .6, .3, .7]))]
    first = M.record("TST", runs, "binary", dataset="one", model="m")
    second = M.record("TST", runs, "binary", dataset="two", model="m", append=True)

    assert set(first.dataset) == {"one"}
    assert set(second.dataset) == {"two"}, "record() must return only the dataset it was given"
    on_disk = pd.read_csv(tmp_path / "results/reproduction/TST_metrics.tsv", sep="\t")
    assert set(on_disk.dataset) == {"one", "two"}, "the file must still accumulate every dataset"
