"""Check the fast covariate-adjusted Cox screen against survival::coxph in R, and against the paper's gene counts.

The paper reports "the number of retained genes increasing from 15 at 1% to 146 at 6% FDR" (Abstract; Results).
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from pipeline import cox_score_p, bh

D = Path("/data/rba4/processed/P0040")
SETS = {"canonical_noamp": ["age_lt3", "met", "sg_Group3", "sg_Group4", "sg_WNT", "lca"],
        "nodisease": ["age_lt3", "met", "sg_Group3", "sg_Group4", "sg_WNT"]}

cl = pd.read_csv(D / "clinical.tsv", sep="\t", index_col=0)
X = pd.read_pickle(D / "expr.pkl").loc[cl.index]
G = X.values
y = cl[["time", "event"]].values
out = {}

for name, cov in SETS.items():
    Z = cl[cov].values.astype(float)
    p = cox_score_p(G, Z, y[:, 0], y[:, 1]); q = bh(p)
    out[name] = {"score_test": {f"fdr_{t:.2f}": int((q < t).sum()) for t in np.arange(0.01, 0.065, 0.01)}}
    np.save(D / f"screen_p_{name}.npy", p)

    # R reference: Wald p of the gene term in coxph(Surv(time, event) ~ covariates + gene), Efron ties
    tsv = Path("/data/rba4/tmp") / f"P0040_{name}.tsv"
    pd.concat([cl[["time", "event"] + cov].reset_index(drop=True), X.reset_index(drop=True)], axis=1).to_csv(tsv, sep="\t", index=False)
    rs = Path("/data/rba4/tmp") / f"P0040_{name}.R"
    rs.write_text(f"""
suppressMessages(library(survival)); suppressMessages(library(parallel))
d <- read.delim("{tsv}", check.names=FALSE)
cov <- c({", ".join(chr(34) + c + chr(34) for c in cov)})
genes <- setdiff(names(d), c("time","event",cov))
f <- as.formula(paste("Surv(time, event) ~", paste(c(cov, "g"), collapse=" + ")))
base <- d[, c("time","event",cov)]
p <- unlist(mclapply(genes, function(gn) {{
  base$g <- d[[gn]]
  s <- try(summary(coxph(f, data=base))$coefficients["g","Pr(>|z|)"], silent=TRUE)
  if (inherits(s,"try-error")) 1 else s
}}, mc.cores=28))
write.table(data.frame(gene=genes, p=p), "{D}/screen_p_R_{name}.tsv", sep="\\t", row.names=FALSE, quote=FALSE)
""")
    subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", str(rs)], check=True)
    r = pd.read_csv(D / f"screen_p_R_{name}.tsv", sep="\t")
    assert list(r.gene) == list(X.columns)
    qr = bh(r.p.values)
    out[name]["R_wald"] = {f"fdr_{t:.2f}": int((qr < t).sum()) for t in np.arange(0.01, 0.065, 0.01)}
    out[name]["spearman_logp"] = float(pd.Series(np.log10(p + 1e-300)).corr(pd.Series(np.log10(r.p.values + 1e-300)), method="spearman"))
    out[name]["max_abs_logp_diff"] = float(np.abs(np.log10(p + 1e-300) - np.log10(r.p.values + 1e-300)).max())
    sel_s, sel_r = set(np.flatnonzero(q < 0.06)), set(np.flatnonzero(qr < 0.06))
    out[name]["jaccard_at_6pct"] = len(sel_s & sel_r) / max(1, len(sel_s | sel_r))

out["published_counts"] = {"fdr_0.01": 15, "fdr_0.06": 146}
(Path(__file__).parent / "check_screening.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
