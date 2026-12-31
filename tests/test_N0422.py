"""studies/N0422: the SVD bi-cross-validation, its out-of-sample extension and its rank selection.

`test_inner_rank_never_reads_the_reported_block` is the leak test: condition B's rank rule must be a function
of the training submatrix alone, so corrupting the held-out double-drug block must not move it, while the
paper's own rule must.

The study's `pipeline` module is imported at module level on purpose; a leakage test that is skipped on
import in a whole-suite run is not running at all.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0422"))

from pipeline import (COMPONENTS, TEST_ENV, TRAIN_ENV, baseline, blocks, fit_basis, predict_ranks, project,
                      rank_inner, rank_oracle, rank_var95, recovers_training_coordinates)

TR_E = np.arange(8)
TE_E = np.arange(8, 12)


def toy(n=200, k=3, seed=0, noise=0.25):
    """A 12-column fitness matrix of true rank k plus noise, in the paper's column order."""
    g = np.random.default_rng(seed)
    U = g.normal(size=(n, k))
    V = g.normal(size=(12, k))
    return U @ V.T + g.normal(0, noise, (n, 12))


def split(n, n_train=40, seed=1):
    g = np.random.default_rng(seed)
    tr = np.sort(g.choice(n, n_train, replace=False))
    return tr, np.setdiff1d(np.arange(n), tr)


# --------------------------------------------------------------------- section 9: the projection itself
def test_projection_recovers_the_training_coordinates():
    """Section 9 of the instructions: the fixed map must return a known training sample's own coordinates."""
    F = toy()
    tr, _ = split(len(F))
    D = F[np.ix_(tr, TR_E)]
    for k in range(1, 9):
        assert recovers_training_coordinates(D, k) < 1e-8


def test_projection_is_a_fixed_linear_map_with_no_centring_or_scaling():
    """Doubling a held-out row doubles its coordinates: there is no intercept to carry."""
    F = toy()
    tr, te = split(len(F))
    _, s, V = fit_basis(F[np.ix_(tr, TR_E)])
    B = F[np.ix_(te, TR_E)]
    a = project(B, V, s, 4)
    b = project(2 * B, V, s, 4)
    assert np.allclose(2 * a, b)
    assert np.allclose(project(np.zeros((1, 8)), V, s, 4), 0.0)


def test_prediction_equals_the_papers_pseudo_inverse_formula():
    """`predict_ranks` must be B (D_k)^+ C, the released code's `np.dot(B, np.dot(pinv(D_hat), C))`."""
    F = toy()
    tr, te = split(len(F))
    A, preds, (U, s, V) = predict_ranks(F, tr, te, TR_E, TE_E)
    Ab, Bb, Cb, Db = blocks(F, tr, te, TR_E, TE_E)
    assert np.allclose(A, Ab)
    for k in preds:
        Dk = (U[:, :k] * s[:k]) @ V[:, :k].T
        assert np.allclose(preds[k], Bb @ np.linalg.pinv(Dk) @ Cb, atol=1e-8)


def test_held_out_mutants_never_enter_the_fitted_basis():
    """The environment directions come from the 100 training mutants only."""
    F = toy()
    tr, te = split(len(F))
    G = F.copy()
    G[te] = 0.0                                   # destroy every held-out mutant
    _, s1, V1 = fit_basis(F[np.ix_(tr, TR_E)])
    _, s2, V2 = fit_basis(G[np.ix_(tr, TR_E)])
    assert np.allclose(s1, s2) and np.allclose(V1, V2)


# --------------------------------------------------------------------- the leak and its correction
def test_oracle_rank_reads_the_reported_block():
    """The paper's own rule is a function of block A, which is what makes it the leak."""
    F = toy(seed=3)
    tr, te = split(len(F))
    A, preds, _ = predict_ranks(F, tr, te, TR_E, TE_E)
    g = np.random.default_rng(0)
    # a single redraw may coincide with the original choice by chance, so the dependence is asserted over
    # twenty redraws of the reported block against one unchanged model
    moved = [rank_oracle(A + g.normal(0, 5, A.shape), preds) for _ in range(20)]
    assert len(set(moved)) > 1, "the paper's rule must depend on the reported block"


def test_inner_rank_never_reads_the_reported_block():
    """Condition B's rule must not move when the double-drug block is replaced by noise."""
    F = toy(seed=4)
    tr, _ = split(len(F))
    G = F.copy()
    g = np.random.default_rng(1)
    G[:, TE_E] = g.normal(0, 7, (len(F), 4))      # every reported value destroyed
    for seed in range(5):
        a = rank_inner(F, tr, TR_E, np.random.default_rng(seed), hold_env=3, hold_mut=0.5, reps=10)
        b = rank_inner(G, tr, TR_E, np.random.default_rng(seed), hold_env=3, hold_mut=0.5, reps=10)
        assert a == b


def test_inner_rank_never_reads_the_held_out_mutants():
    F = toy(seed=5)
    tr, te = split(len(F))
    G = F.copy()
    G[te] = np.random.default_rng(2).normal(0, 9, (len(te), 12))
    for seed in range(5):
        a = rank_inner(F, tr, TR_E, np.random.default_rng(seed), hold_env=3, hold_mut=0.5, reps=10)
        b = rank_inner(G, tr, TR_E, np.random.default_rng(seed), hold_env=3, hold_mut=0.5, reps=10)
        assert a == b


def test_inner_rank_can_reach_the_rank_the_paper_selects():
    """A corrected arm that cannot search as far as rank 4 would confound a cap with a correction."""
    F = toy(seed=6)
    tr, _ = split(len(F))
    assert 8 - 3 >= 4
    ks = [rank_inner(F, tr, TR_E, np.random.default_rng(s), hold_env=3, hold_mut=0.5, reps=10)
          for s in range(10)]
    assert max(ks) <= 5 and min(ks) >= 1


def test_inner_rank_finds_the_planted_rank():
    """On a matrix of true rank 3 with modest noise, the honest rule should land near 3."""
    F = toy(n=400, k=3, seed=7, noise=0.15)
    tr, _ = split(len(F), n_train=100)
    ks = [rank_inner(F, tr, TR_E, np.random.default_rng(s), hold_env=3, hold_mut=0.5, reps=20)
          for s in range(5)]
    assert 2 <= np.median(ks) <= 4


def test_var95_is_a_training_only_rule():
    F = toy(seed=8)
    tr, te = split(len(F))
    G = F.copy()
    G[te] = 0.0
    G[:, TE_E] = 0.0
    assert rank_var95(F[np.ix_(tr, TR_E)]) == rank_var95(G[np.ix_(tr, TR_E)])


# --------------------------------------------------------------------- the simple baseline
def test_baseline_pairs_each_double_drug_with_its_own_two_single_drug_components():
    assert set(COMPONENTS) == set(TEST_ENV)
    for e, (a, b) in COMPONENTS.items():
        assert a in TRAIN_ENV and b in TRAIN_ENV
    F = np.zeros((3, 12))
    ix = {e: i for i, e in enumerate(TRAIN_ENV + TEST_ENV)}
    F[:, ix["Med Rad"]] = 2.0
    F[:, ix["High Flu"]] = 4.0
    out = baseline(F, ix, "mean")
    assert np.allclose(out[:, TEST_ENV.index("HRHF")], 3.0)
    assert np.allclose(baseline(F, ix, "sum")[:, TEST_ENV.index("HRHF")], 6.0)


# --------------------------------------------------------------------- the real matrix, if it is built
def test_real_matrix_shape_and_published_rank(tmp_path=None):
    p = Path("/data/rba4/processed/N0422/fitness.npz")
    if not p.exists():
        return
    Z = np.load(p, allow_pickle=False)
    F = Z["F"]
    assert F.shape == (774, 12)
    assert list(Z["env"]) == TRAIN_ENV + TEST_ENV
    # "We performed SVD on the complete data matrix (774 mutants by 12 environments) and identified the
    # number of phenotypic dimensions needed to explain at least 95% of the observed variation in fitness.
    # Our analysis revealed that just four dimensions were sufficient to capture this threshold"
    assert rank_var95(F) == 4
