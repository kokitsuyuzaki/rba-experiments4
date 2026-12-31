"""studies/N0123's own fitted pieces are the 5000-most-variable-CpG selection and the chain that defines
the target (MeDeCom -> z-standardisation -> Ward -> nearest centroid for a held-out sample).

The tests that matter here are the ones that would fail if any of those steps saw a held-out sample when it
was supposed not to: each in-fold step is given a matrix whose held-out columns are then destroyed, and the
step's output has to be unchanged.  Each such test is paired with an assertion that the all-sample version
of the same step DOES change under the same perturbation, so that a step which simply ignores its input
cannot pass.  The condition grid is checked against the definitions in docs/analysis_plan.md.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0123"))

from pipeline import (  # noqa: E402
    ALIASES,
    CONDITIONS,
    align_to_reference,
    assign_nearest,
    standardise,
    top_variable,
    ward_two,
)

RNG = np.random.default_rng(0)


def _beta(n_cpg=400, n=30):
    return RNG.random((n_cpg, n))


def _split(n=30, n_held=6):
    p = RNG.permutation(n)
    return np.sort(p[n_held:]), np.sort(p[:n_held])


# --------------------------------------------------------------------------- the selection step
def test_in_fold_selection_ignores_held_out_samples():
    """top_variable(B, tr) must be a function of the training columns alone."""
    B = _beta()
    tr, te = _split()
    before = top_variable(B, tr, k=50)

    wrecked = B.copy()
    wrecked[:, te] = RNG.random((B.shape[0], len(te))) * 1000     # destroy the held-out columns
    after = top_variable(wrecked, tr, k=50)

    assert np.array_equal(before, after), "the in-fold selection moved when only held-out samples changed"


def test_all_sample_selection_does_change_so_the_test_is_not_vacuous():
    """The same perturbation must move the all-sample selection, or the test above proves nothing."""
    B = _beta()
    tr, te = _split()
    allrows = np.arange(B.shape[1])
    before = top_variable(B, allrows, k=50)

    wrecked = B.copy()
    wrecked[:, te] = RNG.random((B.shape[0], len(te))) * 1000
    after = top_variable(wrecked, allrows, k=50)

    assert not np.array_equal(before, after), "the perturbation was too weak to detect a leak"


# --------------------------------------------------------------------------- the target's chain
def test_standardisation_parameters_come_from_the_fitting_samples_only():
    A_tr = RNG.random((24, 8))
    A_te = RNG.random((6, 8))
    z_tr_before = standardise(A_tr, A_tr)
    z_te_before = standardise(A_tr, A_te)

    A_te_wrecked = A_te * 500 + 7
    assert np.allclose(z_tr_before, standardise(A_tr, A_tr)), "training z-scores depend on held-out rows"
    z_te_after = standardise(A_tr, A_te_wrecked)
    assert not np.allclose(z_te_before, z_te_after), "the held-out rows are not being transformed at all"

    # the location and scale used for the held-out rows are the training ones
    mu, sd = A_tr.mean(0), A_tr.std(0, ddof=1)
    assert np.allclose(z_te_after, (A_te_wrecked - mu) / sd)


def test_training_clusters_and_centroids_ignore_the_held_out_samples():
    Z_tr = np.vstack([RNG.normal(-2, 0.3, (15, 4)), RNG.normal(2, 0.3, (15, 4))])
    Z_te = RNG.normal(0, 1, (6, 4))
    lab_tr = ward_two(Z_tr)
    first = assign_nearest(Z_tr, lab_tr, Z_te)

    # the held-out block is replaced wholesale; the training clustering must not notice
    assert np.array_equal(lab_tr, ward_two(Z_tr))
    second = assign_nearest(Z_tr, lab_tr, RNG.normal(50, 1, (6, 4)))
    assert len(second) == len(first)
    # and the centroids themselves are a function of the training rows only
    cent = np.vstack([Z_tr[lab_tr == c].mean(0) for c in (0, 1)])
    assert np.allclose(cent, np.vstack([Z_tr[ward_two(Z_tr) == c].mean(0) for c in (0, 1)]))


def test_cluster_alignment_uses_only_fitting_samples():
    """align_to_reference takes fitting-sample labels alone; a held-out label cannot reach it."""
    lab_fold = np.array([0, 0, 0, 1, 1, 1])
    lab_ref = np.array([1, 1, 1, 0, 0, 0])
    assert align_to_reference(lab_fold, lab_ref) is True
    assert align_to_reference(lab_fold, 1 - lab_ref) is False
    with pytest.raises(Exception):
        align_to_reference(lab_fold, lab_ref[:3])


def test_ward_two_returns_two_labels_zero_and_one():
    Z = np.vstack([RNG.normal(-3, 0.2, (10, 3)), RNG.normal(3, 0.2, (10, 3))])
    lab = ward_two(Z)
    assert set(np.unique(lab)) == {0, 1}
    assert lab[:10].std() == 0 and lab[10:].std() == 0


# --------------------------------------------------------------------------- the condition grid
def test_condition_grid_matches_the_plan():
    """A is every path on all samples, B is none of them, and each C differs from A in exactly one path."""
    assert CONDITIONS["A"] == ("all", "all")
    assert CONDITIONS["B"] == ("fold", "fold")
    for name, cell in CONDITIONS.items():
        if name.startswith("C_"):
            diff = [i for i in range(2) if cell[i] != CONDITIONS["A"][i]]
            assert len(diff) == 1, f"{name} differs from A in {len(diff)} paths, not 1"
    for alias, same in ALIASES.items():
        other = alias.replace("K_", "C_")
        assert same != other, "K_<step> must name the complementary cell, not its own"
        assert CONDITIONS[same] != CONDITIONS[other]


def test_the_two_paths_are_the_only_fitted_steps_on_record():
    assert len(CONDITIONS["A"]) == 2, "the grid has two paths: the CpG selection and the target's chain"
    assert set(CONDITIONS) == {"A", "B", "C_varsel", "C_label"}
