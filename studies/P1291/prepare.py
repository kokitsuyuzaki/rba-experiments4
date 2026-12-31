"""CHP Signal of the 19 samples -> samples x probes matrix, each sample standardised over probes (R `scale`)."""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
RAW, OUT = Path("/data/rba4/raw/P1291"), Path("/data/rba4/processed/P1291"); OUT.mkdir(parents=True, exist_ok=True)
R = """
suppressMessages(library(affxparser))
f <- sprintf("%s/%02da.CHP", "/data/rba4/raw/P1291", 1:19)
m <- sapply(f, function(p) readChp(p)$QuantificationEntries$Signal)
rownames(m) <- readLines("/data/rba4/processed/P1291/chp_probeset_order.txt")
colnames(m) <- sprintf("%02da", 1:19)
write.table(round(m, 6), "/data/rba4/processed/P1291/signal.tsv", sep="\t", quote=FALSE)
"""
if not (OUT / "signal.tsv").exists():
    subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", "-e", R], check=True)
S = pd.read_csv(OUT / "signal.tsv", sep="\t", index_col=0)
assert S.shape == (22283, 19), S.shape
Z = S.apply(lambda c: (c - c.mean()) / c.std(ddof=1), axis=0).T      # each sample to mean 0, sd 1 over probes
assert np.allclose(Z.mean(1), 0) and np.allclose(Z.std(1, ddof=1), 1)
Z.to_pickle(OUT / "expr.pkl")
print(Z.shape, Z.index.tolist()[:3], float(S.values.min()), float(S.values.max()))
