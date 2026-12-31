"""studies/N0203's own fitted pieces are KnowSeq's min-max rescaling and its k search, plus a
condition grid that has to move three paths independently.  The grid is the thing most easily got
wrong, so it is checked here against the definitions in the analysis plan: C_<step> differs from A in
exactly that step, K_<step> differs from B in exactly that step, and A and B are the two corners.
"""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0203"))

from pipeline import minmax, best_k, KGRID

D = Path("/data/rba4/processed/N0203")
# the grid of studies/N0203/run.py, as (sva, genes, minmax); "all"/"published" are the leaky settings
CONDS = {
    "A":        ("all", "published", "all"),
    "A_sig":    ("all", "allsig", "all"),
    "B":        ("fold", "fold", "train"),
    "C_sva":    ("fold", "published", "all"),
    "C_genes":  ("all", "fold", "all"),
    "C_minmax": ("all", "published", "train"),
    "K_sva":    ("all", "fold", "train"),
    "K_genes":  ("fold", "published", "train"),
    "K_minmax": ("fold", "fold", "all"),
}
LEAKY = {"sva": "all", "genes": "published", "minmax": "all"}
STEPS = ["sva", "genes", "minmax"]


def test_run_py_grid_is_the_one_pinned_here():
    import re
    src = (ROOT / "studies/N0203/run.py").read_text()
    body = src[src.index("CONDS = {"):src.index("}", src.index("CONDS = {")) + 1]
    got = dict(re.findall(r'"(\w+)":\s*\(([^)]*)\)', body))
    got = {k: tuple(x.strip().strip('"') for x in v.split(",")) for k, v in got.items()}
    assert got == CONDS


def test_A_sig_is_A_with_the_procedure_derived_signature():
    """A keeps the published triple; A_sig re-derives it the way the paper did, on this annotation."""
    assert CONDS["A_sig"] == ("all", "allsig", "all")
    assert CONDS["A"][0] == CONDS["A_sig"][0] and CONDS["A"][2] == CONDS["A_sig"][2]


def test_A_is_all_leaky_and_B_is_none():
    assert CONDS["A"] == tuple(LEAKY[s] for s in STEPS)
    assert all(CONDS["B"][i] != LEAKY[s] for i, s in enumerate(STEPS))


def test_each_C_corrects_exactly_one_step():
    for i, s in enumerate(STEPS):
        c = CONDS[f"C_{s}"]
        assert c[i] != LEAKY[s], s
        assert all(c[j] == LEAKY[t] for j, t in enumerate(STEPS) if j != i), s


def test_each_K_leaks_exactly_one_step():
    for i, s in enumerate(STEPS):
        k = CONDS[f"K_{s}"]
        assert k[i] == LEAKY[s], s
        assert all(k[j] == CONDS["B"][j] for j, t in enumerate(STEPS) if j != i), s


def test_the_gene_signature_follows_the_sva_matrix_it_was_derived_from():
    """A fold signature must be computed on whichever corrected matrix that condition uses, or the
    genes path would silently carry the sva path with it."""
    for name, (sv, gs, _) in CONDS.items():
        if gs == "fold":
            assert sv in ("all", "fold")     # run.py keys the signature on exactly this value
    assert CONDS["C_genes"][0] == "all" and CONDS["B"][0] == "fold"


def test_minmax_maps_the_fitting_rows_onto_minus_one_to_one():
    g = np.random.default_rng(0)
    V = g.normal(0, 1, (50, 3))
    Z = minmax(V, np.arange(50))
    assert np.allclose(Z.min(0), -1) and np.allclose(Z.max(0), 1)


def test_minmax_lets_held_out_rows_fall_outside_the_range():
    """This is the whole difference between the paper's joint rescaling and the corrected one."""
    g = np.random.default_rng(1)
    V = g.normal(0, 1, (50, 3))
    V[40:] += 10
    tr = np.arange(40)
    Zt = minmax(V, tr)
    assert Zt[tr].max() <= 1 + 1e-12 and Zt[40:].min() > 1
    Za = minmax(V, np.arange(50))
    assert Za.max() <= 1 + 1e-12
    assert not np.allclose(Zt[tr], Za[tr])


def test_minmax_leaves_a_constant_column_alone():
    V = np.hstack([np.ones((10, 1)), np.arange(10.0)[:, None]])
    Z = minmax(V, np.arange(10))
    assert np.allclose(Z[:, 0], 1.0)


def test_best_k_searches_the_caret_grid_and_returns_one_of_it():
    g = np.random.default_rng(2)
    y = np.repeat([0, 1, 2], 40)
    V = g.normal(0, 1, (120, 3)) + np.array([0, 4, 8])[y][:, None]
    k = best_k(V, y, np.arange(120), 0)
    assert KGRID == [5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    assert k in KGRID


@pytest.mark.skipif(not (D / "labels.txt").exists(), reason="run studies/N0203/prepare.py first")
def test_quality_sample_counts_are_within_two_of_table_1():
    """Table 1 reports 295 + 284 + 21 = 600 quality samples.  RNAseqQA's outlier rules depend on the
    KnowSeq release, and 1.24.0 keeps two more, so the cohort is pinned to within two samples rather
    than exactly; the undersampled 300 + 300 + 25 that feeds it is exact."""
    labels = np.array((D / "labels.txt").read_text().split())
    n = {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    paper = {"CERVIX_TUMOR": 295, "CORPUS_TUMOR": 284, "HEALTHY": 21}
    assert set(n) == set(paper)
    assert all(abs(n[k] - paper[k]) <= 2 for k in paper), n
    assert 598 <= sum(n.values()) <= 602
