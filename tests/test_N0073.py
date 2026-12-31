"""studies/N0073: the WGCNA modules, their eigengenes and the choice of module by the stage labels.

`test_corrected_fold_ignores_the_held_out_libraries` is the leak test.  `test_eigengene_of_a_held_out_sample_
uses_only_training_directions` is the out-of-sample extension the brief asks to be stated: a held-out library
is centred and scaled by the training rows' statistics and projected onto the training first singular vector,
so no held-out library contributes to the direction it is scored on.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0073"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import DePanel, ModuleSelect, VarGenes, Wgcna
from sklearn.linear_model import LogisticRegression


def toy(n=80, p=300, seed=0):
    """Four ordered stages, one block of genes rising with stage and one unrelated block."""
    g = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n // 4)
    X = g.normal(5.0, 1.0, (n, p))
    rise = g.normal(0, 0.3, 60) + 1.0
    X[:, :60] += np.outer(y.astype(float), rise)
    noise = g.normal(0, 1, n)
    X[:, 60:120] += np.outer(noise, g.normal(0, 0.3, 60) + 1.0)
    return X, y


def est():
    return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                              max_iter=5000)


def pipe(k=200):
    return Pipe([Stage("vargenes", VarGenes(k), leak="L2"),
                 Stage("wgcna", Wgcna(power=6, min_size=20, max_modules=8), leak="L3"),
                 Stage("modsel", ModuleSelect(2), leak="L4")], est())


def test_vargenes_reads_no_label():
    X, y = toy()
    a = VarGenes(100).fit(X, y).get_support()
    b = VarGenes(100).fit(X, y[::-1]).get_support()
    assert np.array_equal(a, b) and a.sum() == 100


def test_wgcna_finds_more_than_one_module_and_its_eigengenes_span_the_samples():
    X, y = toy()
    V = VarGenes(200).fit(X).transform(X)
    w = Wgcna(power=6, min_size=20, max_modules=8).fit(V)
    E = w.transform(V)
    assert len(w.modules_) >= 2
    assert E.shape == (len(y), len(w.modules_))
    assert np.all(E.std(0) > 0)


def test_eigengene_of_a_held_out_sample_uses_only_training_directions():
    X, y = toy()
    V = VarGenes(200).fit(X).transform(X)
    tr, te = splits(y, "stratified", 4, 0)[0]
    w = Wgcna(power=6, min_size=20, max_modules=8).fit(V[tr])
    a = w.transform(V)
    g = np.random.default_rng(7)
    Vb = V.copy()
    Vb[te[0]] = g.normal(20.0, 3.0, V.shape[1])
    b = w.transform(Vb)
    other = np.setdiff1d(np.arange(len(y)), [te[0]])
    assert np.allclose(a[other], b[other])
    assert not np.allclose(a[te[0]], b[te[0]])


def test_module_selection_is_the_step_that_reads_the_labels():
    X, y = toy()
    V = VarGenes(200).fit(X).transform(X)
    E = Wgcna(power=6, min_size=20, max_modules=8).fit(V).transform(V)
    a = ModuleSelect(2).fit(E, y).get_support()
    b = ModuleSelect(2).fit(E, np.random.default_rng(1).permutation(y)).get_support()
    assert not np.array_equal(a, b)


def test_de_panel_finds_the_stage_related_block():
    X, y = toy()
    d = DePanel(40).fit(X, y)
    assert d.get_support().sum() == 40
    assert d.get_support()[:60].sum() >= 30


@pytest.mark.parametrize("leaky,should_change",
                         [(frozenset(), False),
                          (frozenset({"vargenes", "wgcna", "modsel"}), True)])
def test_corrected_fold_ignores_the_held_out_libraries(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "stratified", 4, 0)[0]
    p = pipe()
    Xtr_a, ytr_a, _, fit_a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(17)
    Xb, yb = X.copy(), y.copy()
    Xb[te] = g.normal(25.0, 5.0, (len(te), X.shape[1]))
    yb[te] = (yb[te] + 2) % 4
    Xtr_b, ytr_b, _, fit_b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same = (np.array_equal(dict(fit_a)["vargenes"].get_support(),
                           dict(fit_b)["vargenes"].get_support())
            and np.array_equal(dict(fit_a)["modsel"].get_support(),
                               dict(fit_b)["modsel"].get_support())
            and np.shape(Xtr_a) == np.shape(Xtr_b) and np.allclose(Xtr_a, Xtr_b))
    assert np.array_equal(ytr_a, ytr_b)
    assert (not same) is should_change
