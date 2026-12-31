"""Check the ComBat substitution: scripts/rba4/steps.ComBat against R's sva::ComBat on this study's data.

The released code calls neuroCombat; that package is not in the environment, so the audit uses the
parametric empirical-Bayes ComBat of the shared library. Both are implementations of Johnson, Li and
Rabinovich (2007) with the batch as the only design column. This script runs both the library's version
and sva::ComBat, which is the reference implementation of the same method, on 400 genes of the imputed
774-sample matrix of this study and reports the largest absolute disagreement.

Result recorded in notes.md: max |difference| = 1.6e-9, i.e. 1e-12 of the data's standard deviation.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from rba4.steps import ComBat                                           # noqa: E402

D = Path("/data/rba4/processed/P0085")
TMP = Path("/data/rba4/tmp/P0085")
R_BIN = "/data/conda/envs/rba4-r/bin/Rscript"

R_CODE = """
suppressMessages(library(sva))
d <- as.matrix(read.table("{t}/cb_in.tsv", sep="\\t"))
b <- read.table("{t}/cb_batch.tsv")[,1]
r <- ComBat(dat=d, batch=b, mod=NULL, par.prior=TRUE, prior.plots=FALSE)
p <- as.matrix(read.table("{t}/cb_py.tsv", sep="\\t"))
cat(sprintf("max_abs_diff %.3e  relative_to_sd %.3e  correlation %.12f\\n",
            max(abs(r-p)), max(abs(r-p))/sd(as.vector(d)), cor(as.vector(r), as.vector(p))))
"""


def main(n_genes=400, seed=0):
    TMP.mkdir(parents=True, exist_ok=True)
    from pipeline import Impute                                          # noqa: E402
    X = pd.read_pickle(D / "expr_raw.pkl")
    meta = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0)
    b = pd.Categorical(meta.batch.values).codes.astype(float)
    M = Impute().fit(np.column_stack([b, X.values])).transform(np.column_stack([b, X.values]))[:, 1:]
    g = np.sort(np.random.default_rng(seed).choice(M.shape[1], n_genes, replace=False))
    sub = M[:, g]
    out = ComBat(n_cov=0).fit(np.column_stack([b, sub])).transform(np.column_stack([b, sub]))
    np.savetxt(TMP / "cb_in.tsv", sub.T, delimiter="\t")                 # sva wants genes x samples
    np.savetxt(TMP / "cb_py.tsv", out.T, delimiter="\t")
    pd.Series(meta.batch.values).to_csv(TMP / "cb_batch.tsv", index=False, header=False)
    print(subprocess.run([R_BIN, "-e", R_CODE.format(t=TMP)], capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
