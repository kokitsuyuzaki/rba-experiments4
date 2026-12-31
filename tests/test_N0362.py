"""N0362: the fit scope of GSVA, the split, and the feature assembly.

`pipeline` is imported at module level on purpose: a leakage test that only imports inside a function passes
in isolation and silently does nothing in a whole-suite run.

The checks that GSVA's out-of-sample extension is exact live in `studies/N0362/gsva.R check`, because they
need the GSVA C routine; `test_gsva_check_script_reports_exact_recovery` runs that script when R is present
and asserts its three numbers, so the claim is tested here too rather than only asserted in notes.md.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0362")]

import pipeline  # noqa: E402
from pipeline import ARCHS, EPOCHS, PROC, build, cell_line_split, drug_mean_baseline, features  # noqa: E402

PAIRS = PROC / "pairs_gdsc.parquet"
GSVA_ALL = PROC / "gsva_all.tsv.gz"
RSCRIPT = Path("/data/conda/envs/rba4-r/bin/Rscript")


# ---------------------------------------------------------------- the split

def test_split_is_cell_line_disjoint_and_ninety_ten():
    cells = np.array([f"c{i}" for i in range(550)])
    for s in range(5):
        tr, te = cell_line_split(cells, s)
        assert len(tr) == 495 and len(te) == 55
        assert not set(tr) & set(te)
        assert set(tr) | set(te) == set(cells)


def test_different_seeds_give_different_held_out_cell_lines():
    cells = np.array([f"c{i}" for i in range(550)])
    held = [tuple(cell_line_split(cells, s)[1]) for s in range(5)]
    assert len(set(held)) == 5


@pytest.mark.skipif(not PAIRS.exists(), reason="prepared pairs not built")
def test_no_cell_line_drug_pair_is_in_both_parts():
    import pandas as pd
    pairs = pd.read_parquet(PAIRS)
    cells = np.array(sorted(pairs.cell_line.unique()))
    tr, te = cell_line_split(cells, 0)
    m = pairs.cell_line.isin(set(tr)).to_numpy()
    assert m.sum() + (~m).sum() == len(pairs)
    assert not set(pairs.cell_line[m]) & set(pairs.cell_line[~m])


# ---------------------------------------------------------------- the published counts

@pytest.mark.skipif(not PAIRS.exists(), reason="prepared pairs not built")
def test_prepared_data_matches_the_papers_own_counts():
    """550 cell lines, 173 compounds, 80056 pairs, 100 drug descriptor columns."""
    import pandas as pd
    pairs = pd.read_parquet(PAIRS)
    assert len(pairs) == 80056
    assert pairs.cell_line.nunique() == 550
    assert pairs.drug.nunique() == 173
    assert sum(c.startswith("d") and c[1:].isdigit() for c in pairs.columns) == 100


@pytest.mark.skipif(not GSVA_ALL.exists(), reason="condition-A GSVA scores not built")
def test_score_matrix_covers_every_cell_line_of_the_pairs():
    import pandas as pd
    paths, cells, S = pipeline.read_scores(GSVA_ALL)
    pairs = pd.read_parquet(PAIRS)
    assert set(pairs.cell_line) <= set(cells)
    assert S.shape == (len(paths), len(cells)) and np.isfinite(S).all()
    assert len(paths) == len(set(paths))


# ---------------------------------------------------------------- feature assembly

def test_features_put_the_cell_lines_pathways_then_that_drugs_descriptors():
    import pandas as pd
    S = np.arange(12, dtype=np.float32).reshape(3, 4)          # 3 pathways x 4 cell lines
    cells = np.array(["a", "b", "c", "d"])
    pairs = pd.DataFrame(dict(cell_line=["c", "a", "d"], drug=["x", "y", "x"]))
    desc = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    X = features(S, cells, pairs, desc)
    assert X.shape == (3, 5)
    assert np.allclose(X[0], [2, 6, 10, 1, 2])                 # cell line "c" is column 2 of S
    assert np.allclose(X[1], [0, 4, 8, 3, 4])
    assert np.allclose(X[2], [3, 7, 11, 5, 6])


def test_network_input_width_matches_the_papers_1429_and_the_first_two_layers_are_fixed():
    m = build(ARCHS[0], 1429)
    assert m[0].in_features == 1429 and m[0].out_features == 1429
    assert m[2].in_features == 1429 and m[2].out_features == 512
    assert m[-1].out_features == 1
    for a in ARCHS:
        # "the number of layers varied between 2 and 6" counts the searched layers: the released weights
        # have 2, 5, 2, 3 and 4 of them on top of the two fixed ones (1429 and 512), so the range is over
        # what Hyperband searched, not over the depth of the whole network.
        assert 2 <= len(a["units"]) <= 6, a
        assert all(128 <= u <= 256 and u % 4 == 0 for u in a["units"]), a
        assert a["dropout"] in (0.1, 0.2, 0.3, 0.4, 0.5) and a["lr"] in (1e-3, 1e-4, 1e-5)
    assert EPOCHS == 50 and len(ARCHS) == 5


def test_baseline_uses_only_the_training_pairs():
    import pandas as pd
    pairs = pd.DataFrame(dict(cell_line=["a", "b", "c", "d"], drug=["x", "x", "y", "y"],
                              ln_ic50=[1.0, 3.0, 10.0, 20.0]))
    m = np.array([True, False, True, False])
    p = drug_mean_baseline(pairs, m)
    assert np.allclose(p, [1.0, 1.0, 10.0, 10.0])         # the held-out values never enter a mean


# ---------------------------------------------------------------- the fit scope of GSVA

@pytest.mark.skipif(not RSCRIPT.exists() or not (ROOT / "studies/N0362/gsva.R").exists(),
                    reason="R environment not available")
def test_gsva_check_script_reports_exact_recovery():
    """The three verifications section 9 of the instructions asks for, run end to end.

    1. with every column in the fit, the reimplemented pipeline equals gsva() exactly;
    2. the training columns scored through the training-fitted CDF equal gsva() on the training submatrix;
    3. perturbing the other held-out samples moves a held-out sample's scores by 0 under B and not under A.
    """
    r = subprocess.run([str(RSCRIPT), str(ROOT / "studies/N0362/gsva.R"), "check"],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    out = r.stdout
    assert "fit on all columns reproduces gsva(): max |diff| = 0 " in out, out
    assert "training samples recovered through the training-fitted CDF: max |diff| = 0 " in out, out
    line = [ln for ln in out.splitlines() if "perturbing" in ln][0]
    under_b, under_a = line.rsplit("by ", 1)[1].replace(" under B,", "").split(" under A")[0].split()
    assert float(under_b) == 0.0, line
    assert float(under_a) > 0.0, line


@pytest.mark.skipif(not (PROC / "gsva_s0.tsv.gz").exists(), reason="condition-B GSVA scores not built")
def test_condition_B_scores_differ_from_condition_A_on_the_held_out_cell_lines():
    import pandas as pd
    pairs = pd.read_parquet(PAIRS)
    cells = np.array(sorted(pairs.cell_line.unique()))
    tr, te = cell_line_split(cells, 0)
    pa, ca, A = pipeline.read_scores(GSVA_ALL)
    pb, cb, B = pipeline.read_scores(PROC / "gsva_s0.tsv.gz")
    keep = np.intersect1d(pa, pb)
    ia = {p: i for i, p in enumerate(pa)}
    ib = {p: i for i, p in enumerate(pb)}
    A = A[[ia[p] for p in keep]][:, np.isin(ca, te)]
    B = B[[ib[p] for p in keep]][:, np.isin(cb, te)]
    assert A.shape == B.shape
    assert not np.allclose(A, B), "the two arms produced identical features; the fit scope did not change"
    assert np.corrcoef(A.ravel(), B.ravel())[0, 1] > 0.5, "the two arms should still be the same measurement"
