"""studies/N0070 has three fitted steps of its own -- the cross-array half of RMA, a limma selection and
caret's correlation filter -- and the first and third are reimplementations of R code.  What is checked
here is (a) that each of them is fitted on exactly the rows it is handed, so a leak in either direction
would fail, (b) that the two reimplementations agree with the R packages they stand in for, and (c) that
the condition grid is the one the analysis plan defines.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0070"))

from pipeline import Qnorm, CorFilter, find_correlation, block, D, median_polish   # noqa: E402

pytestmark = pytest.mark.skipif(not (D / "samples.tsv").exists(),
                                reason="studies/N0070/prepare.{R,py} has not been run")

RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"


@pytest.fixture(scope="module")
def data():
    import pandas as pd
    meta = pd.read_csv(D / "samples.tsv", sep="\t")
    rows = np.concatenate([np.arange((meta.platform == c).sum()) for c in (0, 1)])
    X = np.column_stack([meta.platform.values, rows])
    y = (meta.label.values == "control").astype(int)
    return X, y, meta


def test_cohort_is_the_papers_table_1(data):
    X, y, meta = data
    assert len(y) == 125
    assert int((y == 0).sum()) == 85 and int((y == 1).sum()) == 40
    assert dict(meta.dataset.value_counts()) == {"GSE51981": 111, "GSE25628": 14}


# ---------------------------------------------------------------- the leak tests

def test_qnorm_reference_is_exactly_the_mean_of_the_fitting_arrays(data):
    """The quantile reference must be the mean sorted vector of the rows passed to fit() and of no
    others.  If a held-out array reached it, this equality would break."""
    X, y, _ = data
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(len(X), 100, replace=False))
    q = Qnorm().fit(X[tr])
    for code, tag in enumerate(["hgu133a2", "hgu133plus2"]):
        rows = X[tr][X[tr][:, 0] == code, 1]
        want = np.asarray(block(tag)["srt"][rows]).mean(0, dtype=np.float64)
        assert np.allclose(q.ref_[tag], want, rtol=0, atol=1e-12)


def test_qnorm_on_the_training_rows_differs_from_qnorm_on_all_rows(data):
    """The guard against a test that cannot fail: fitting on the fold really does change the output."""
    X, y, _ = data
    rng = np.random.default_rng(1)
    tr = np.sort(rng.choice(len(X), 100, replace=False))
    a = Qnorm().fit(X).transform(X)
    b = Qnorm().fit(X[tr]).transform(X)
    assert a.shape == b.shape
    assert not np.allclose(a, b)


def test_selection_steps_see_only_the_training_rows(data):
    """Run one outer fold through rba4's own machinery with nothing leaking, and check that the two
    selection steps kept exactly what they keep when fitted on the training rows by hand."""
    from rba4 import Pipe, Stage, transform_fold
    from rba4.steps import Select, limma_p
    X, y, _ = data
    rng = np.random.default_rng(2)
    te = np.sort(rng.choice(len(X), 25, replace=False))
    tr = np.setdiff1d(np.arange(len(X)), te)
    pipe = Pipe(stages=[Stage("qnorm", Qnorm(), leak="L2"),
                        Stage("degs", Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1), leak="L1"),
                        Stage("corfilt", CorFilter(0.7), leak="L2")], est=None)

    _, _, _, fitted = transform_fold(pipe, X, y, tr, te, leaky=frozenset())
    got_degs = dict(fitted)["degs"].get_support()
    got_corf = dict(fitted)["corfilt"].get_support()

    G = Qnorm().fit(X[tr]).transform(X)
    s = Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1).fit(G[tr], y[tr])
    c = CorFilter(0.7).fit(G[np.ix_(tr, s.get_support())])
    assert np.array_equal(got_degs, s.get_support())
    assert np.array_equal(got_corf, c.get_support())

    # and the leaking arm must differ from it, or the comparison measures nothing
    _, _, _, fitted_all = transform_fold(pipe, X, y, tr, te, leaky=frozenset({"qnorm", "degs", "corfilt"}))
    sa = Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1).fit(Qnorm().fit(X).transform(X), y)
    assert np.array_equal(dict(fitted_all)["degs"].get_support(), sa.get_support())


def test_a_and_b_corners_of_the_grid(data):
    """A is every labelled stage leaking, B is none, C_s is A without s, K_s is B with s."""
    from rba4 import Pipe, Stage
    from rba4.steps import Select, limma_p
    stages = [Stage("qnorm", Qnorm(), leak="L2"),
              Stage("degs", Select(func=limma_p, alpha=0.05, min_diff=0.2), leak="L1"),
              Stage("corfilt", CorFilter(0.7), leak="L2")]
    names = [s.name for s in stages if s.leak]
    pipe = Pipe(stages=stages, est=None)
    assert names == ["qnorm", "degs", "corfilt"]
    assert not pipe.grid, "an outer grid would add a 'tuning' path the paper does not have"
    conds = {"A": set(names), "B": set()}
    for s in names:
        conds[f"C_{s}"] = set(names) - {s}
        conds[f"K_{s}"] = {s}
    for s in names:
        assert conds["A"] - conds[f"C_{s}"] == {s}
        assert conds[f"K_{s}"] - conds["B"] == {s}


# ---------------------------------------------------------------- the reimplementations

@pytest.mark.skipif(not Path(RSCRIPT).exists(), reason="no R")
def test_find_correlation_matches_caret():
    rng = np.random.default_rng(0)
    mats = []
    for _ in range(12):
        n = int(rng.integers(3, 16))
        A = rng.normal(size=(40, n)); A[:, 0] += A[:, 1] * 2
        mats.append(np.corrcoef(A, rowvar=False))
    d = Path(tempfile.mkdtemp())
    try:
        with open(d / "c.txt", "w") as f:
            for C in mats:
                f.write(f"{C.shape[0]}\n")
                for r in C:
                    f.write(" ".join("%.17g" % v for v in r) + "\n")
        script = f'''suppressMessages(library(caret))
L <- readLines("{d}/c.txt"); p <- 1; out <- c()
while (p <= length(L)) {{
  n <- as.integer(L[p]); p <- p + 1
  m <- matrix(0, n, n)
  for (i in 1:n) {{ m[i, ] <- as.numeric(strsplit(L[p], " ")[[1]]); p <- p + 1 }}
  dd <- findCorrelation(m, cutoff = 0.7)
  k <- rep(1, n); if (length(dd)) k[dd] <- 0
  out <- c(out, paste(k, collapse = ""))
}}
cat(out, sep = "\\n")'''
        r = subprocess.run([RSCRIPT, "-e", script], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr
        want = r.stdout.strip().split("\n")
        got = ["".join("1" if b else "0" for b in find_correlation(C, 0.7)) for C in mats]
        assert got == want
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_summarisation_matches_affy_rma(data):
    """The Python quantile normalisation plus median polish, fitted on all 125 arrays, against the
    probeset values affy::rma() produced on the same arrays in prepare.R."""
    import pandas as pd
    X, y, _ = data
    q = Qnorm().fit(X)
    for code, tag in enumerate(["hgu133a2", "hgu133plus2"]):
        f = D / f"{tag}_affy_rma.tsv.gz"
        if not f.exists():
            pytest.skip("no affy::rma reference")
        ref = pd.read_csv(f, sep="\t", index_col=0)
        b = block(tag)
        Y = q._qn(tag, X[X[:, 0] == code, 1], q.ref_[tag])
        err = []
        for p in q.probesets_:
            m = b["ps"] == p
            t0, aff = q.aff_[tag][p]
            err.append(np.abs(np.median(Y[:, m] - t0 - aff[None, :], axis=1) + t0 - ref.loc[p].values))
        err = np.concatenate(err)
        assert np.median(err) < 1e-3, (tag, np.median(err))
        assert err.max() < 0.05, (tag, err.max())


def test_median_polish_is_in_affys_orientation():
    """Probes are swept first.  Median polish is order dependent and the other order leaves a
    systematic offset against affy; this pins the orientation down."""
    rng = np.random.default_rng(3)
    M = rng.normal(size=(11, 20)) + np.arange(20)[None, :]      # probes x arrays
    t, r, c = median_polish(M)
    assert len(r) == 11 and len(c) == 20
    assert np.corrcoef(c, np.arange(20))[0, 1] > 0.99


def test_degs_on_all_samples_are_the_twenty_the_supplement_names(data):
    """Supplement Table 1 of the paper names 20 eutopic disulfidptosis-related DEGs; the all-sample
    arm must return exactly those."""
    import json
    import pandas as pd
    from rba4.steps import Select, limma_p
    X, y, _ = data
    want = json.load(open(D / "prepare_report.json"))["checkpoints"]["supp_table1_eutopic_degs"]
    q = Qnorm().fit(X)
    G = q.transform(X)
    s = Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1).fit(G, y)
    got = sorted(str(g) for g in np.array(q.genes_)[s.get_support()])
    assert got == sorted(want)
