"""studies/N0229 adds two fitted steps, and both are the leaking ones: the 8,000-gene MAD filter the
paper names and the StandardScaler the released code adds two lines later.  Both act on the expression
block only -- the 33 cancer-type dummies and the mutation-burden column are appended afterwards and
are never scaled -- so these tests pin that the block boundary is respected and that each step is
fitted on exactly the rows it is handed.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0229"))

from pipeline import MadKeep, ScaleExpr
from rba4 import Pipe, Stage, transform_fold

PROC = Path("/data/rba4/processed/N0229")
SUMMARY = Path("/data/rba4/src/N0229/x/pancancer-master/classifiers/RAS/classifier_summary.txt")


def block(n=50, p=20, c=4, seed=0):
    """n samples, p expression columns, c covariate columns appended at the right."""
    g = np.random.default_rng(seed)
    # a deterministic spread so that the MAD is strictly increasing in the column index
    E = (np.linspace(-1, 1, n)[:, None] + g.normal(0, 1e-3, (n, p))) * np.arange(1, p + 1)
    C = g.integers(0, 2, (n, c)).astype(float) * 100.0     # covariates on a wholly different scale
    return np.hstack([E, C]), p


def test_mad_filter_keeps_the_largest_mad_columns_and_all_covariates():
    X, p = block()
    m = MadKeep(n=5, n_expr=p).fit(X)
    Z = m.transform(X)
    assert Z.shape == (len(X), 5 + (X.shape[1] - p))
    assert np.allclose(Z[:, -4:], X[:, -4:])               # covariates pass through untouched
    assert m.mask_[-5:].all() and not m.mask_[:-5].any()   # the five largest-MAD expression columns


def test_mad_filter_uses_the_fitting_rows_only():
    g = np.random.default_rng(1)
    X = np.hstack([g.normal(0, 0.01, (40, 10)), g.normal(0, 1, (40, 2))])
    X[20:, 0] = g.normal(0, 50, 20)                        # variable only among the held-out rows
    tr = np.arange(20)
    assert not MadKeep(n=3, n_expr=10).fit(X[tr]).mask_[0]
    assert MadKeep(n=3, n_expr=10).fit(X).mask_[0]


def test_scaler_standardises_the_expression_block_only():
    X, p = block(seed=2)
    Z = ScaleExpr(n_cov=X.shape[1] - p).fit(X).transform(X)
    assert np.allclose(Z[:, :p].mean(0), 0, atol=1e-9)
    assert np.allclose(Z[:, :p].std(0), 1, atol=1e-9)
    assert np.allclose(Z[:, p:], X[:, p:])                 # the authors append covariates unscaled


def test_scaler_centres_held_out_rows_with_the_training_mean():
    X, p = block(seed=3)
    tr = np.arange(25)
    s = ScaleExpr(n_cov=X.shape[1] - p).fit(X[tr])
    Z = s.transform(X)
    assert np.allclose(Z[tr, :p].mean(0), 0, atol=1e-9)
    assert not np.allclose(Z[:, :p].mean(0), 0, atol=1e-6)  # the held-out rows are not re-centred


def test_the_two_steps_follow_the_leaky_set():
    X, p = block(n=60, p=30, c=4, seed=4)
    y = np.repeat([0, 1], 30)
    pipe = Pipe([Stage("mad", MadKeep(n=10, n_expr=p), leak="L2"),
                 Stage("scale", ScaleExpr(n_cov=X.shape[1] - p), leak="L2")], None)
    tr, te = np.arange(40), np.arange(40, 60)
    seen = {}
    for leaky in (frozenset(), frozenset({"mad"}), frozenset({"scale"}), frozenset({"mad", "scale"})):
        _, _, _, fitted = transform_fold(pipe, X, y, tr, te, leaky, seed=0)
        f = dict(fitted)
        seen[tuple(sorted(leaky))] = (f["mad"].mask_.copy(), f["scale"].mu_.copy())
    # the MAD mask depends only on whether "mad" leaked, the scaler mean only on whether "scale" did
    assert np.array_equal(seen[()][0], seen[("scale",)][0])
    assert np.array_equal(seen[("mad",)][0], seen[("mad", "scale")][0])
    assert not np.allclose(seen[()][1], seen[("scale",)][1])


@pytest.mark.skipif(not SUMMARY.exists(), reason="authors' repository not cloned")
def test_published_numbers_come_from_the_authors_own_summary():
    """The paper says 'above 84%'; the released classifier_summary.txt gives the figures used here."""
    t = SUMMARY.read_text()
    g = lambda k: float([l for l in t.splitlines() if l.startswith(k)][0].split("\t")[1])
    assert abs(g("Testing AUROC") - 0.8411712278494285) < 1e-12
    assert abs(g("Cross Validation AUROC") - 0.8433298575856399) < 1e-12
    assert g("Number of Features") == 8034          # 8,000 genes + 33 dummies + log10 mutation count
    assert g("Optimal Alpha") == 0.1 and g("Optimal L1") == 0.15


@pytest.mark.skipif(not (PROC / "prepare_report.json").exists(), reason="run studies/N0229/prepare.py first")
def test_cohort_sizes_match_the_paper():
    r = json.loads((PROC / "prepare_report.json").read_text())
    assert r["n_model"] == 4759                      # 4,283 + 476, the paper's own split sizes
    assert r["published_train_test"] == [4283, 476]
    assert r["n_model_positive"] + r["n_model_negative"] == r["n_model"]
    assert abs(r["n_model_positive"] * 0.9 - 909) < 5   # "909 tumors with non-silent somatic Ras variants"
    assert len(r["diseases_used"]) == 16
    assert r["diseases_used"] == r["diseases_auto_filter"]


DECISIONS = Path("/data/rba4/src/N0229/x/pancancer-master/classifiers/RAS/classifier_decisions.tsv")


@pytest.mark.skipif(not (DECISIONS.exists() and (PROC / "model.pkl").exists()),
                    reason="run studies/N0229/prepare.py, and clone the authors' repository")
def test_the_modelling_set_and_labels_are_the_authors_own():
    """classifiers/RAS/classifier_decisions.tsv records, per sample, the authors' own include flag,
    hypermutator flag and Ras status.  The rebuilt freeze has to agree with all three exactly, or the
    audit would be measuring a different cohort."""
    import pandas as pd
    d = pd.read_csv(DECISIONS, sep="\t", index_col=0)
    m = pd.read_pickle(PROC / "model.pkl")
    assert len(d) == 9074 and int(d.include.sum()) == 4759 and int(d.hypermutated.sum()) == 377
    assert set(d.index[d.include == 1]) == set(m.index)
    assert np.array_equal(d.total_status.reindex(m.index).to_numpy(int), m.y.to_numpy(int))
    assert int(m.y.sum()) == 1011


@pytest.mark.skipif(not (DECISIONS.exists() and (PROC / "model.pkl").exists()),
                    reason="run studies/N0229/prepare.py, and clone the authors' repository")
def test_the_holdout_split_is_the_authors_own():
    """Scoring the authors' own stored decision values on the split rebuilt here must return their
    reported AUROCs.  This is what separates 'the pipeline differs' from 'the estimator differs':
    the inputs and the split are theirs, so only the fitted SGD can account for the rest."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    d = pd.read_csv(DECISIONS, sep="\t", index_col=0)
    m = pd.read_pickle(PROC / "model.pkl")
    y = m.y.to_numpy(int)
    strat = (m.disease.astype(str) + "_" + m.y.astype(str)).to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=0.1, random_state=0, stratify=strat)
    w = d.weight.reindex(m.index).to_numpy()
    assert len(te) == 476 and len(tr) == 4283
    assert int(y[tr].sum()) == 909 and int((y[tr] == 0).sum()) == 3374
    assert abs(roc_auc_score(y[tr], w[tr]) - 0.8993839514360447) < 0.005   # their Training AUROC
    assert abs(roc_auc_score(y[te], w[te]) - 0.8411712278494285) < 0.005   # their Testing AUROC
