"""studies/N0280 has one fitted step that no other study here has — GSVA, whose expression-level statistic
is a kernel estimate of each gene's distribution *across* the samples — plus a clustering whose labels decide
what the next step contrasts.  Both are easy to get wrong in a way that quietly leaks, so the tests below
are mostly leak detectors of the same shape:

    fit a stage on the training rows, change a held-out row beyond recognition, and check that nothing the
    training rows see has moved.  A stage fitted on all samples fails that; a stage fitted in the fold passes.

The converse is checked too, because a condition grid in which the leaky arm does not actually leak would
make A and B agree for the wrong reason.

`test_gsva_matches_the_package` pins the reimplementation against GSVA 2.4.9 itself: the reference scores in
/data/rba4/processed/N0280/gsva_reference_R.tsv.gz were written by `gsvaScores(gsvaRanks(gsvaParam(...)))`
on the all-sample ComBat matrix.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "studies" / "N0280"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0280"))

from pipeline import (P, BatchCorrect, GeneScreen, Gsva, Subtype, ZScore, cox_univariate, load,  # noqa: E402
                      logrank_p)
from rba4.core import Pipe, Stage, splits, transform_fold  # noqa: E402

D = Path("/data/rba4/processed/N0280")
STAGES = ["batch", "gsva", "subtype", "genes", "zscore"]


@pytest.fixture(scope="module")
def data():
    if not (D / "X.npy").exists():
        pytest.skip("studies/N0280/prepare.py has not been run")
    return load()


@pytest.fixture(scope="module")
def small(data):
    """A cheap slice: every sample, but only the genes of the metabolic pathways plus some filler.

    The leak tests do not depend on the gene universe, only on which *rows* each step was fitted on, so a
    narrow matrix keeps them fast.  The index mapping is rebuilt for the slice.
    """
    M, y, genes, ids, sets, batch = data
    keep = sorted({i for v in sets.values() for i in v} | set(range(0, len(genes), 97)))
    remap = {old: new for new, old in enumerate(keep)}
    sub = {k: [remap[i] for i in v] for k, v in sets.items()}
    sub = {k: v for k, v in sub.items() if len(v) >= 10}
    Ms = np.c_[M[:, :P], M[:, P:][:, keep]]
    return Ms, y, len(keep), sub, batch


def pipe_of(G, sets):
    return Pipe(
        stages=[
            Stage("batch", BatchCorrect(n_genes=G), leak="L2"),
            Stage("gsva", Gsva(n_genes=G, sets=sets), leak="L2"),
            Stage("subtype", Subtype(n_genes=G), leak="L1"),
            Stage("genes", GeneScreen(n_genes=G), leak="L1"),
            Stage("zscore", ZScore(), leak="L2"),
        ],
        est=None,
    )


# --------------------------------------------------------------------------------- the leak detectors

@pytest.mark.parametrize("stage", STAGES)
def test_a_corrected_stage_ignores_the_held_out_rows(small, stage):
    """Fit every stage inside the fold, wreck a held-out row, and demand the training rows do not move.

    This is the test that fails if any fitted step leaks: with `leaky=()` nothing the model is trained on
    may depend on a sample it is about to be scored on.
    """
    M, y, G, sets, batch = small
    pipe = pipe_of(G, sets)
    tr, te = splits(y, "kfold", 5, 0)[0]
    a = transform_fold(pipe, M, y, tr, te, leaky=frozenset(), seed=0)[0]

    M2 = M.copy()
    M2[te[0], P:] = M2[te[0], P:].mean() + 50.0 * np.random.default_rng(0).standard_normal(G)
    b = transform_fold(pipe, M2, y, tr, te, leaky=frozenset(), seed=0)[0]

    assert a.shape == b.shape, f"{stage}: the corrected arm changed shape when a held-out row changed"
    assert np.allclose(a, b, atol=1e-9), (
        f"the training matrix moved when held-out row {te[0]} was altered: some step is still fitted on "
        f"all samples")


@pytest.mark.parametrize("stage", STAGES)
def test_the_leaky_arm_really_leaks(small, stage):
    """The mirror image: with the stage in the leaky set, a held-out row must reach the training rows.

    Without this, a C_/K_ pair could differ from A and B for no reason at all.
    """
    M, y, G, sets, batch = small
    pipe = pipe_of(G, sets)
    tr, te = splits(y, "kfold", 5, 0)[0]
    rng = np.random.default_rng(1)
    M2 = M.copy()
    M2[te, P:] += 30.0 * rng.standard_normal((len(te), G))

    a = transform_fold(pipe, M, y, tr, te, leaky=frozenset([stage]), seed=0)[0]
    b = transform_fold(pipe, M2, y, tr, te, leaky=frozenset([stage]), seed=0)[0]
    if a.shape != b.shape:
        return                      # the selection itself changed, which is already a leak
    assert not np.allclose(a, b, atol=1e-9), (
        f"stage {stage} was put in the leaky set but held-out rows did not reach the training matrix")


def test_gsva_kernel_is_fitted_only_on_its_own_rows(small):
    """The GSVA-specific version of the same check, at the level of the pathway scores."""
    M, y, G, sets, batch = small
    tr, te = splits(y, "kfold", 5, 0)[0]
    g = Gsva(n_genes=G, sets=sets).fit(M[tr])
    s1 = g.transform(M)[tr][:, P + G:]
    M2 = M.copy()
    M2[te[0], P:] += 100.0
    s2 = g.transform(M2)[tr][:, P + G:]
    assert np.allclose(s1, s2, atol=1e-12), "the kernel was estimated from rows outside the fitting set"


def test_subtype_assigns_held_out_rows_to_the_nearest_training_centroid(small):
    M, y, G, sets, batch = small
    tr, te = splits(y, "kfold", 5, 0)[0]
    Z = Gsva(n_genes=G, sets=sets).fit(M[tr]).transform(M)
    s = Subtype(n_genes=G).fit(Z[tr], y[tr])
    lab = s.transform(Z)[:, 1].astype(int)
    W = (Z[:, P + G:][:, s.mask_] - s.mu_) / s.sd_
    d = ((W[:, None, :] - s.cent_[None, :, :]) ** 2).sum(2)
    assert np.array_equal(lab, d.argmin(1)), "a held-out row was not given its nearest centroid's label"
    assert len(s.cent_) == 3, "the paper fixes three metabolic subtypes"


def test_gene_screen_never_hands_the_model_an_empty_matrix(small):
    M, y, G, sets, batch = small
    for seed in range(3):
        tr, te = splits(y, "kfold", 5, seed)[0]
        Z = Gsva(n_genes=G, sets=sets).fit(M[tr]).transform(M)
        Z = Subtype(n_genes=G).fit(Z[tr], y[tr]).transform(Z)
        gs = GeneScreen(n_genes=G).fit(Z[tr], y[tr])
        assert gs.transform(Z).shape[1] >= 1


# ----------------------------------------------------------------- the reimplementations, against theirs

def test_gsva_matches_the_package(data):
    """GSVA 2.4.9 on the same matrix, through its own two-step API."""
    ref = D / "gsva_reference_R.tsv.gz"
    if not ref.exists():
        pytest.skip("no GSVA reference on this machine")
    import pandas as pd
    M, y, genes, ids, sets, batch = data
    G = len(genes)
    R = pd.read_csv(ref, sep="\t", index_col=0)[list(sets)].to_numpy(float)
    Z = BatchCorrect(n_genes=G).fit_transform(M)
    S = Gsva(n_genes=G, sets=sets).fit(Z).scores(Z[:, P:P + G])
    assert S.shape == R.shape
    assert np.abs(S - R).max() < 0.05, "the GSVA reimplementation drifted from GSVA 2.4.9"
    assert np.corrcoef(S.ravel(), R.ravel())[0, 1] > 0.9999


def test_cox_and_logrank_agree_with_lifelines(data):
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test
    import pandas as pd
    M, y, genes, ids, sets, batch = data
    rng = np.random.default_rng(0)
    X = M[:, P:P + 6] + rng.standard_normal((len(y), 6)) * 1e-6
    p, b = cox_univariate(X, y)
    for j in range(3):
        c = CoxPHFitter().fit(pd.DataFrame({"x": X[:, j], "t": y[:, 0], "e": y[:, 1]}), "t", "e")
        assert abs(p[j] - c.summary.p.iloc[0]) < 1e-3
        assert abs(b[j] - c.summary.coef.iloc[0]) < 1e-3
    pl = logrank_p(X, y)
    m = X[:, 0] > np.median(X[:, 0])
    lr = logrank_test(y[m, 0], y[~m, 0], y[m, 1], y[~m, 1])
    assert abs(pl[0] - lr.p_value) < 1e-6


def test_maximally_selected_screen_is_the_one_the_run_uses():
    """The pathway filter reproduces the paper's count only with the cutpoint maximised; pin that choice."""
    assert Subtype().cuts == "maxsel"
    assert Subtype.CUTS.min() == pytest.approx(0.20) and Subtype.CUTS.max() == pytest.approx(0.80)


def test_condition_grid_is_the_plans(data):
    """A, B, C_<step> and K_<step> as docs/analysis_plan.md section 2 defines them."""
    M, y, genes, ids, sets, batch = data
    names = [s.name for s in pipe_of(len(genes), sets).stages]
    assert names == STAGES
    conds = {"A": set(names), "B": set()}
    for s in names:
        conds[f"C_{s}"] = set(names) - {s}
        conds[f"K_{s}"] = {s}
    for s in names:
        assert conds["A"] - conds[f"C_{s}"] == {s}
        assert conds[f"K_{s}"] - conds["B"] == {s}


def test_the_arm_named_B_is_the_one_with_the_model_choice_nested():
    """The plan's B nests the model choice when the paper makes one, and this paper does.

    docs/analysis_plan.md section 2 requires nested CV in B when the paper picks features, a rank or a model;
    this paper picks the best of 117 strategies on the cohort it reports.  Section 10's aggregation reads the
    arm literally named B out of the metrics table and measures every C_* and K_* against it, so recording
    the cheaper algorithm-pinned corner under that name would put a delta in the cross-study table that no
    verdict was computed from.  That is exactly the slip this test exists to catch.
    """
    f = HERE / "results.json"
    if not f.exists():
        pytest.skip("studies/N0280/run.py has not been run")
    res = json.loads(f.read_text())
    nested = set(res.get("nested_arms", {}).get("conditions", []))
    assert "B" in nested, "the arm named B must be the nested one"
    assert {f"K_{s}" for s in STAGES} <= nested, "K_<step> is anchored to B, so it is nested too"
    assert not {c for c in nested if c.startswith(("B_preproc", "Kp_"))}, \
        "the algorithm-pinned corners must not be recorded as the plan's conditions"


def test_only_arms_the_plan_defines_reach_the_aggregation():
    """Section 10 sweeps up A, B and every C_*/K_*; nothing else may wear those names."""
    f = ROOT / "results/reproduction/N0280_metrics.tsv"
    if not f.exists():
        pytest.skip("studies/N0280/run.py has not been run")
    import pandas as pd
    seen = set(pd.read_csv(f, sep="\t").condition.unique())
    allowed = {"A", "B"} | {f"C_{s}" for s in STAGES + ["tuning"]} | {f"K_{s}" for s in STAGES + ["tuning"]}
    assert {c for c in seen if c in ("A", "B") or c.startswith(("C_", "K_"))} <= allowed


def test_metrics_file_keeps_a_and_b_on_the_same_samples():
    f = ROOT / "results/predictions/N0280.tsv.gz"
    if not f.exists():
        pytest.skip("studies/N0280/run.py has not been run")
    import pandas as pd
    d = pd.read_csv(f, sep="\t")
    assert {"A", "B"} <= set(d.condition)
    for seed, g in d.groupby("seed"):
        s = {c: set(map(str, h["sample"])) for c, h in g.groupby("condition") if c in ("A", "B")}
        assert len(s) == 2, f"seed {seed} does not carry both A and B"
        assert s["A"] == s["B"]
