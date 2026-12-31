"""studies/N0150: the variance threshold, the Pearson screen and SMOTE.

The load-bearing test is `test_corrected_fold_ignores_the_held_out_rows`: with no stage in the leaking set,
replacing every held-out row by noise must leave the training matrix, the training labels and the selected
feature set bit-identical, and with the stages in the leaking set it must not. That is the definition of the
correction, and it would fail if any fitted step still saw a test row.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0150"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import COLUMNS, CONSTANT, PCCWho, Smote, VarThresh, WHO_KEEP, rf

PROC = Path("/data/rba4/processed/N0150")
PREFILTER = np.array([c not in set(CONSTANT) for c in COLUMNS])


def toy(n=600, seed=0):
    """Binary symptom-like table: two constant columns, some positively and some negatively correlated."""
    g = np.random.default_rng(seed)
    y = (g.random(n) < 0.8).astype(int)                       # the paper's ~4:1 imbalance
    X = np.zeros((n, len(COLUMNS)))
    for j, c in enumerate(COLUMNS):
        if c in set(CONSTANT):
            continue
        if c in set(WHO_KEEP):                                # negatively correlated, kept by the fixed list
            X[:, j] = (g.random(n) < np.where(y == 1, 0.35, 0.6)).astype(float)
        else:
            X[:, j] = (g.random(n) < np.where(y == 1, 0.65, 0.3)).astype(float)
    return X, y


def pipe():
    return Pipe([Stage("vthresh", VarThresh(), leak="L2"),
                 Stage("select", PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=PREFILTER), leak="L1"),
                 Stage("smote", Smote(), kind="resample", leak="L5")], rf())


def test_variance_threshold_drops_exactly_the_constant_columns():
    X, y = toy()
    v = VarThresh().fit(X)
    assert v.mask_.sum() == 18
    assert sorted(np.array(COLUMNS)[~v.mask_]) == sorted(CONSTANT)


def test_pccwho_keeps_positive_correlations_and_the_fixed_external_list():
    X, y = toy()
    Z = VarThresh().fit(X).transform(X)
    s = PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=PREFILTER).fit(Z, y)
    kept = set(s.names_in_[s.mask_])
    assert set(WHO_KEEP) <= kept                              # the external list is kept whatever its sign
    assert all(s.r_[i] > 0 for i, n in enumerate(s.names_in_) if s.mask_[i] and n not in set(WHO_KEEP))
    assert not any(s.mask_[i] for i, n in enumerate(s.names_in_)
                   if s.r_[i] <= 0 and n not in set(WHO_KEEP))


def test_pccwho_rejects_a_mismatched_prefilter():
    """The whitelist is lined up with the input columns through `prefilter`; a wrong one must not pass."""
    X, y = toy()
    Z = VarThresh().fit(X).transform(X)
    with pytest.raises(AssertionError):
        PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=np.ones(len(COLUMNS), bool)).fit(Z, y)


def test_smote_returns_the_original_rows_first():
    """rba4.core.transform_fold asserts this; if imblearn ever stopped doing it, condition A would be wrong."""
    X, y = toy()
    Xr, yr = Smote(random_state=0).fit_resample(X, y)
    assert np.allclose(Xr[: len(y)], X) and np.array_equal(yr[: len(y)], y)
    assert np.bincount(yr.astype(int))[0] == np.bincount(yr.astype(int))[1]


@pytest.mark.parametrize("leaky,should_change", [(frozenset(), False),
                                                 (frozenset({"vthresh", "select", "smote"}), True)])
def test_corrected_fold_ignores_the_held_out_rows(leaky, should_change):
    X, y = toy()
    tr, te = splits(y, "holdout", 10, 0, None, 0.3)[0]
    p = pipe()
    a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    # destroy the held-out rows: invert their informative features and their labels. The two constant columns
    # are left alone, because making them vary would change which columns the variance threshold removes and
    # the test would then be about the column count rather than about the leak.
    Xb, yb = X.copy(), y.copy()
    Xb[np.ix_(te, np.flatnonzero(PREFILTER))] = 1.0 - Xb[np.ix_(te, np.flatnonzero(PREFILTER))]
    yb[te] = 1 - yb[te]
    b = transform_fold(p, Xb, yb, tr, te, leaky, seed=0)

    same_train = a[0].shape == b[0].shape and np.allclose(a[0], b[0]) and np.array_equal(a[1], b[1])
    sel_a = next(o.get_support() for n, o in a[3] if n == "select")
    sel_b = next(o.get_support() for n, o in b[3] if n == "select")
    same_sel = np.array_equal(sel_a, sel_b)
    if should_change:
        assert not (same_train and same_sel), "condition A must depend on the held-out rows"
    else:
        assert same_train, "condition B's training matrix must not depend on the held-out rows"
        assert same_sel, "condition B's selected features must not depend on the held-out rows"


@pytest.mark.skipif(not (PROC / "symptoms.pkl").exists(), reason="run studies/N0150/prepare.py first")
def test_deposit_matches_the_paper():
    import json

    import pandas as pd
    d = pd.read_pickle(PROC / "symptoms.pkl")
    lab = pd.read_csv(PROC / "labels.tsv", sep="\t")
    chk = json.loads((PROC / "prepare_check.json").read_text())
    assert d.shape == (5434, 20) and int(lab.y.sum()) == 4383 and int((lab.y == 0).sum()) == 1051
    # Table 3 of the paper, recomputed: 17 of its 18 correlations agree to three decimals
    assert chk["table3"]["n_matching_to_3dp"] >= 17
    assert chk["variance_at_80pc_threshold"]["n_left"] == 18
    # the property the paper never reports, and the reason its hold-out is optimistic whatever the order
    assert chk["duplicate_rows"]["n_distinct_predictor_patterns"] < 500
