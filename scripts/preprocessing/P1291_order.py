"""Identify which probe set each CHP entry belongs to.

The CHP files store MAS 5.0 Signal without probe-set names. MAS 5.0 recomputed from the CEL files with the
HG-U133A chip description carries names, so each CHP row is matched to the recomputed row whose 19-array
profile it follows; a profile over 19 arrays identifies a probe set essentially uniquely.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
P = Path("/data/rba4/processed/P1291"); P.mkdir(parents=True, exist_ok=True)
R = r"""
suppressMessages({library(affxparser); library(affy)})
st <- get(load("/data/rba4/raw/P1291/E-MEXP-3260.eSet.r")); ab <- st[[1]]
s <- sprintf("%02da", 1:19)
m5 <- suppressMessages(exprs(mas5(ab[, paste0(s, ".CEL")], normalize = FALSE)))
chp <- sapply(s, function(x) readChp(sprintf("/data/rba4/raw/P1291/%s.CHP", x))$QuantificationEntries$Signal)
write.table(m5, "/data/rba4/processed/P1291/mas5_named.tsv", sep = "\t", quote = FALSE)
write.table(chp, "/data/rba4/processed/P1291/chp_signal_unnamed.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
"""
if not (P / "mas5_named.tsv").exists():
    subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", "-e", R], check=True)
M = pd.read_csv(P / "mas5_named.tsv", sep="\t", index_col=0)
C = pd.read_csv(P / "chp_signal_unnamed.tsv", sep="\t")
assert M.shape == C.shape == (22283, 19)
A, B = np.log2(M.values + 1), np.log2(C.values + 1)
from scipy.spatial import cKDTree
d, i = cKDTree(A).query(B, k=2, workers=-1)
names = M.index.values[i[:, 0]]
dup = pd.Series(names).duplicated(keep=False).sum()
print(f"distance to best match: median {np.median(d[:, 0]):.4f}, 99th {np.quantile(d[:, 0], .99):.3f}; "
      f"gap to runner-up: median {np.median(d[:, 1] - d[:, 0]):.3f}; rows in a duplicated assignment: {dup}")
# the few ambiguous rows are resolved by a one-to-one assignment restricted to them
if dup:
    from scipy.optimize import linear_sum_assignment
    amb = np.flatnonzero(pd.Series(names).duplicated(keep=False).values)
    pool = np.unique(np.concatenate([i[amb, 0], i[amb, 1]]))
    cost = np.linalg.norm(B[amb][:, None, :] - A[pool][None, :, :], axis=2)
    r, c = linear_sum_assignment(cost); names[amb[r]] = M.index.values[pool[c]]
assert len(set(names)) == 22283 and set(names) == set(M.index)
res = np.abs(np.log2((C.values + 1) / (M.loc[names].values + 1)))
print(f"after assignment |log2 ratio|: median {np.median(res):.5f}, 99th {np.quantile(res, .99):.4f}, max {res.max():.3f}")
assert np.quantile(res, .99) < 0.05
affx = np.char.startswith(names.astype(str), "AFFX"); print("AFFX probe sets:", affx.sum(), "all first:", affx[: affx.sum()].all())
Path(P / "chp_probeset_order.txt").write_text("\n".join(names) + "\n")
