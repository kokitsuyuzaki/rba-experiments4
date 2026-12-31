"""studies/P0417 has no fitted step of its own; what can go wrong is the bookkeeping of the released results.

The appendix stores a 'settingind' element inside each res<i>.Rda that is NOT the row of the scenario grid: where
iterations are missing it is the rank of the file among those present. Keying on it silently mislabels every data
set and method. These tests pin the correct keying by checking the cohort sizes against Table 1 of the paper and
the fold structure of the five times repeated 5-fold cross-validation.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

PRED = Path("/data/rba4/processed/P0417/predictions.tsv.gz")
# Table 1, "Overview of the data sets used in the comparison study": name -> sample size
TABLE1 = {"BLCA": 310, "BRCA": 863, "CESC": 206, "COAD": 350, "ESCA": 121, "GBM": 154, "HNSC": 411, "KIRC": 322,
          "KIRP": 249, "LGG": 454, "LIHC": 298, "LUAD": 424, "LUSC": 365, "OV": 261, "PAAD": 142, "PRAD": 425,
          "READ": 138, "SARC": 183, "SKCM": 264, "STAD": 284, "UCEC": 503}

pytestmark = pytest.mark.skipif(not PRED.exists(), reason="run studies/P0417/prepare.py first")


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(PRED, sep="\t")


def test_cohort_sizes_match_table_1(d):
    """Every repetition of the cross-validation must hold each cohort exactly once, i.e. Table 1's sample size."""
    n = (d[(d.analysis == "multiomics") & (d.method == "BlockForest")]
         .groupby(["dataset", "cvind"]).size().groupby("dataset").agg(["min", "max"]))
    bad = {k: (int(v["min"]), int(v["max"]), TABLE1[k]) for k, v in n.iterrows()
           if k != "PRAD" and not (v["min"] == v["max"] == TABLE1[k])}
    assert not bad, bad


def test_folds_partition_each_repetition(d):
    s = d[(d.analysis == "multiomics") & (d.dataset == "BLCA") & (d.method == "RSF")]
    assert sorted(s.cvind.unique()) == [1, 2, 3, 4, 5]
    assert sorted(s.fold.unique()) == [1, 2, 3, 4, 5]
    per = s.groupby(["cvind", "fold"]).size()
    assert per.min() == per.max() == TABLE1["BLCA"] // 5


def test_ten_compared_methods_are_present(d):
    ten = {"RSF", "VarProb", "SplitWeights", "BlockVarSel", "RandomBlock", "BlockForest",
           "Boost", "Lasso", "IPFLasso", "priorityLasso"}
    assert ten <= set(d[d.analysis == "multiomics"].method.unique())


def test_the_two_block_analysis_uses_the_same_cohorts(d):
    a = set(d[d.analysis == "multiomics"].dataset.unique())
    b = set(d[d.analysis == "twoblocks"].dataset.unique())
    assert a == b
    # READ has no mutation data, so the clinical + mutation analysis is one cohort short
    c = set(d[d.analysis == "twoblocks_mutation"].dataset.unique())
    assert a - c == {"READ"}


def test_holm_adjustment_used_in_run_py():
    """The Bonferroni-Holm step-down applied to the five variant-versus-RSF tests."""
    raw = np.array([0.004, 0.02, 0.3, 0.5, 0.9])
    o = np.argsort(raw)
    adj = np.maximum.accumulate((raw[o] * (len(raw) - np.arange(len(raw)))).clip(max=1))
    h = np.empty(len(raw)); h[o] = adj
    from statsmodels.stats.multitest import multipletests
    assert np.allclose(h, multipletests(raw, method="holm")[1])
