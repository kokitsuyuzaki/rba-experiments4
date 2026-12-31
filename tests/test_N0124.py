"""N0124: the fold design, the feedback-loop metric, and that condition B really is leak-free."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0124")]

from rba4 import Pipe, Stage, transform_fold  # noqa: E402
import pipeline as P  # noqa: E402


#: strains per species in the deposited database (Supplementary Table S3): 14 C. albicans,
#: 14 C. tropicalis, 14 C. krusei, 13 C. glabrata, 13 C. guilliermondii, 13 C. parapsilosis,
#: 13 C. neoformans = 94 isolates, so 94 - 14 = 80 training patients per fold.
STRAINS_PER_SPECIES = [14, 14, 14, 13, 13, 13, 13]


def toy(n_per=60, seed=0):
    """Seven species with the real strain counts, each strain with `n_per` spectra on 12 channels."""
    rng = np.random.default_rng(seed)
    sp, st, rows = [], [], []
    for s in range(7):
        for k in range(STRAINS_PER_SPECIES[s]):
            name = f"sp{s}_strain{k}"
            rows.append(rng.normal(s, 1.0, size=(n_per, 12)) + rng.normal(0, 0.3, size=(1, 12)))
            sp += [f"sp{s}"] * n_per
            st += [name] * n_per
    return np.vstack(rows).astype(np.float32), np.array(st), np.array(sp)


def test_fold_design_matches_the_paper():
    X, st, sp = toy()
    folds, test_strains = P.make_folds(st, sp, seed=0, n_train=20, n_test=10)
    assert len(folds) == 10
    for (tr, te), ts in zip(folds, test_strains):
        assert len(ts) == 14, "14 patient isolates are assigned to the test set"
        assert len(set(sp[np.isin(st, ts)])) == 7
        counts = {s: sum(sp[st == t][0] == s for t in ts) for s in np.unique(sp)}
        assert set(counts.values()) == {2}, "2 patients per each species"
        assert len(set(st[tr])) == 80, "the remaining 80 patients are the train set"
        assert len(tr) == 80 * 20 and len(te) == 14 * 10
        assert not set(tr.tolist()) & set(te.tolist())
        assert not set(st[tr]) & set(ts), "no spectrum of a held-out patient is in the training set"
    assert {s for ts in test_strains for s in ts} == set(np.unique(st))


def test_condition_B_fits_nothing_on_held_out_spectra():
    """The leak test. With no stage in `leaky`, the scaler and the PCA basis must be functions of
    the training rows alone: perturbing only the held-out rows must leave them bit-identical.
    Under condition A the same perturbation must change them."""
    X, st, sp = toy()
    folds, _ = P.make_folds(st, sp, seed=1, n_train=20, n_test=10)
    tr, te = folds[0]
    pipe = Pipe(stages=[Stage("scale", P.Standardize(), leak="L2"),
                        Stage("pca", P.PCA100(3), leak="L3")], est=None)

    held = np.setdiff1d(np.arange(len(X)), tr)
    Xp = X.copy()
    Xp[held] += 25.0  # only rows outside the training set move

    def fitted(mat, leaky):
        _, _, _, f = transform_fold(pipe, mat, sp, tr, te, leaky=leaky)
        d = dict(f)
        return d["scale"].mu_.copy(), d["pca"].V_.copy()

    b0, b1 = fitted(X, frozenset()), fitted(Xp, frozenset())
    assert np.array_equal(b0[0], b1[0]), "B: the scaler saw a held-out spectrum"
    assert np.array_equal(b0[1], b1[1]), "B: the PCA basis saw a held-out spectrum"

    a0, a1 = fitted(X, frozenset({"scale", "pca"})), fitted(Xp, frozenset({"scale", "pca"}))
    assert not np.allclose(a0[0], a1[0]), "A should depend on every spectrum"


def test_condition_A_uses_every_spectrum_for_the_fit():
    X, st, sp = toy()
    folds, _ = P.make_folds(st, sp, seed=2, n_train=20, n_test=10)
    tr, te = folds[0]
    pipe = Pipe(stages=[Stage("scale", P.Standardize(), leak="L2")], est=None)
    _, _, _, f = transform_fold(pipe, X, sp, tr, te, leaky=frozenset({"scale"}))
    assert np.allclose(dict(f)["scale"].mu_, X.mean(0), atol=1e-5)
    _, _, _, f = transform_fold(pipe, X, sp, tr, te, leaky=frozenset())
    assert np.allclose(dict(f)["scale"].mu_, X[tr].mean(0), atol=1e-5)


def test_pca_out_of_sample_extension_is_a_projection():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 12)).astype(np.float32)
    m = P.PCA100(4).fit(X[:150])
    z = m.transform(X[150:])
    assert z.shape == (50, 4)
    assert np.allclose(z, (X[150:] - m.mu_) @ m.V_, atol=1e-5)


def test_feedback_loop_follows_the_stated_rule():
    # 3 of the first 5 agree -> decided on 5 spectra
    pred = np.array(["a", "a", "a", "b", "c"] + ["b"] * 45)
    call, lab, used, un = P.patient_level(pred, np.array(["a"] * 50), np.array(["p"] * 50), seed=0)
    assert used[0] in (5, 10, 15)
    # a patient whose first five are all distinct cannot be decided on five
    pred = np.array(["a", "b", "c", "d", "e"] * 10)
    call, lab, used, un = P.patient_level(pred, np.array(["a"] * 50), np.array(["p"] * 50), seed=0)
    assert used[0] > 5, "max(freq) < 3 must pool another 5 spectra"
    assert used[0] <= 15, "the Results report a ceiling of 15 spectra per isolate"
    # unanimous: decided at once, correctly
    pred = np.array(["z"] * 50)
    call, lab, used, un = P.patient_level(pred, np.array(["z"] * 50), np.array(["p"] * 50), seed=0)
    assert call[0] == "z" and used[0] == 5 and not un[0]


@pytest.mark.skipif(not (ROOT / "results/predictions/N0124.tsv.gz").exists(), reason="run.py not run")
def test_A_and_B_cover_the_same_samples():
    """`index` is the per-spectrum key (a row of the 115,129-row matrix). The `sample` column is the
    measurement batch (instrument + isolate + replicate, 272 of them), so it is not unique per row and
    cannot carry this guarantee on its own."""
    import pandas as pd
    d = pd.read_csv(ROOT / "results/predictions/N0124.tsv.gz", sep="\t")
    assert {"A", "B"} <= set(d.condition)
    for s in sorted(d.seed.unique()):
        key = ["fold", "index"]
        a = d[(d.condition == "A") & (d.seed == s)].sort_values(key)[key].to_numpy().tolist()
        b = d[(d.condition == "B") & (d.seed == s)].sort_values(key)[key].to_numpy().tolist()
        assert a == b, f"A and B evaluate different spectra at seed {s}"
        # No spectrum is scored twice *within* a fold. Across the ten folds of one repetition a
        # spectrum can recur, because 10 folds x 14 held-out isolates over 94 isolates must repeat
        # isolates ("so that all patients have entered the train or test set for at least once"), and
        # two draws of 50 spectra from the same isolate may overlap. A and B score the identical
        # multiset of (fold, spectrum) pairs, which is what the pairing needs; paper_metric.py takes
        # each isolate's first held-out fold so the paper's 94-patient denominator is not inflated.
        g = d[(d.condition == "A") & (d.seed == s)]
        assert not g.duplicated(["fold", "index"]).any(), "a spectrum is scored twice inside one fold"


@pytest.mark.skipif(not (ROOT / "results/reproduction/N0124_metrics.tsv").exists(), reason="run.py not run")
def test_metrics_tsv_carries_the_papers_own_statistic():
    """plan section 10 aggregates from this file, and the comparison has to be on the paper's own
    statistic: patient-level accuracy by majority vote, not the spectrum-pooled accuracy."""
    import pandas as pd
    sys.path.insert(0, str(ROOT / "studies/N0124"))
    import run as R

    d = pd.read_csv(ROOT / "results/reproduction/N0124_metrics.tsv", sep="\t")
    conds = set(d.condition.unique())
    assert {"A", "B"} <= conds
    for m in R.PAPER_METRICS:
        got = set(d.loc[d.metric == m, "condition"].unique())
        assert got == conds, f"{m} missing for {conds - got}"
        n = d[d.metric == m].groupby("condition").size()
        assert n.nunique() == 1 and n.iloc[0] == d.seed.nunique(), \
            f"{m} must have one row per repetition for every condition"
        v = d.loc[d.metric == m, "value"]
        assert v.between(0, 1).all()
    # the headline metric must be the one meta.yaml names as primary
    import yaml
    meta = yaml.safe_load((ROOT / "studies/N0124/meta.yaml").read_text())
    assert meta["primary"]["metric"] in set(d.metric.unique()), \
        "meta.yaml primary.metric is not a metric column value in the TSV"
