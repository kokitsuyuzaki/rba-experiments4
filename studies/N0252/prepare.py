"""N0252 (doi:10.1016/j.xcrm.2021.100369) -> matrices for the ComBat-across-batches audit.

Two matrices are produced, because the public deposit is *downstream* of the step under audit.

  deposit.pkl   Metabolomics Workbench ST001849 (4 analyses: polar +/-, lipid +/-) = 707 metabolites x
                700 plasma samples.  This matrix is already ComBat-corrected across all nine LC/MS
                batches: in log2 space the spread of the nine per-batch metabolite means is 0.02
                against a within-batch spread of 1.07.  It is the matrix the authors' released
                modelling notebook consumes, so it supports condition A0, but it cannot be the input
                to a ComBat step that is being re-fitted.

  prebatch.pkl  the authors' released pre-ComBat peak-area table
                covid_19_analysis/data/old/QTof-B1-8_pHILIC_HSS_pos-neg_forMPP.csv = the same 707
                metabolites x 616 samples, batches 1-8 only.  Per-batch means still differ (spread
                0.68 against 1.01 within), and applying rba4.steps.ComBat to log2 of it reproduces
                the authors' own QTof-B1-8_pHILIC_HSS_pos-neg_forMPP_normalized.csv to 1e-3, which
                both identifies it as the true input of the step and validates the implementation.

Labels come from Experiment-Parameters_b1-9_updated_5_25_21_drug_annotation_excluded_6_23_21.csv
(released with the code) and are cross-checked against the SUBJECT_SAMPLE_FACTORS of the deposit.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0252")
SRC = Path("/data/rba4/src/N0252/x/covid_19_analysis-master")
OUT = Path("/data/rba4/processed/N0252"); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/home/ubuntu/rba-experiments4/scripts")
from rba4.steps import ComBat


def mwtab_blocks(path):
    """Every MS_METABOLITE_DATA table of an mwTab file, as one frame (rows AN#|metabolite)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").split("\n")
    starts = [i for i, l in enumerate(lines) if l.startswith("#METABOLOMICS WORKBENCH")] + [len(lines)]
    out, meta = [], []
    for a in range(len(starts) - 1):
        blk = lines[starts[a]:starts[a + 1]]
        aid = re.search(r"ANALYSIS_ID:(AN\d+)", blk[0]).group(1)
        for l in blk:
            if l.startswith("SUBJECT_SAMPLE_FACTORS"):
                f = l.split("\t")
                d = {k.strip(): v.strip() for k, v in (p.split(":", 1) for p in f[3].split("|"))}
                meta.append({**d, "subject": f[1], "sample": f[2]})
        if "MS_METABOLITE_DATA_START" not in blk:
            continue
        i0, i1 = blk.index("MS_METABOLITE_DATA_START"), blk.index("MS_METABOLITE_DATA_END")
        hdr = blk[i0 + 1].split("\t")[1:]
        rows = [l.split("\t") for l in blk[i0 + 3:i1]]
        out.append(pd.DataFrame([[float(v) for v in r[1:]] for r in rows],
                                index=[f"{aid}|{r[0]}" for r in rows], columns=hdr))
    return pd.concat(out), pd.DataFrame(meta).drop_duplicates("sample").set_index("sample")


def batch_spread(L, b):
    """Median over metabolites of the sd of the per-batch means, and of the within-batch sd (log2)."""
    ks = np.unique(b)
    mb = np.array([L[b == k].mean(0) for k in ks])
    return float(np.median(mb.std(0))), float(np.median([L[b == k].std(0).mean() for k in ks]))


# ---------------------------------------------------------------- deposit (post-ComBat, batches 1-9)
D, F = mwtab_blocks(RAW / "ST001849_mwtab.txt")
assert D.shape == (707, 700), D.shape
F = F.loc[D.columns]
batch = F["batch"].astype(int).to_numpy()
L = np.log2(D.to_numpy(float)).T                                   # samples x metabolites
dep_across, dep_within = batch_spread(L, batch)

icu = F["Admitted to the ICU"].to_numpy()
d0p = (F["WU day of presentation"] == "d0") & (F["SARS-CoV-2 Positive"] == "Yes")
sev = (icu == "Yes").astype(int)                                   # "None" = no ICU admission = non-severe
dep = pd.DataFrame(L, index=D.columns, columns=D.index)
dep.insert(0, "batch", batch); dep.insert(1, "severe", sev); dep.insert(2, "d0_covpos", d0p.to_numpy().astype(int))
dep.insert(3, "subject", F["subject"].to_numpy())
dep.to_pickle(OUT / "deposit.pkl")

# ---------------------------------------------------------- pre-ComBat peak areas (batches 1-8 only)
pre = pd.read_csv(SRC / "data/old/QTof-B1-8_pHILIC_HSS_pos-neg_forMPP.csv", low_memory=False)
post = pd.read_csv(SRC / "data/old/QTof-B1-8_pHILIC_HSS_pos-neg_forMPP_normalized.csv", low_memory=False)
cols = [c for c in pre.columns if re.match(r"B\d_", c)]
assert len(cols) == 616 and list(pre["Compound Name"]) == list(post["Compound Name"])
P = np.log2(pre[cols].to_numpy(float)).T
Q = np.log2(post[cols].to_numpy(float)).T
pb = np.array([int(c.split("_")[0][1]) for c in cols])
pre_across, pre_within = batch_spread(P, pb)
chk = ComBat(n_cov=0).fit(np.hstack([pb[:, None].astype(float), P])).transform(np.hstack([pb[:, None].astype(float), P]))
combat_maxdiff = float(np.abs(chk - Q).max())

par = pd.read_csv(SRC / "data/Experiment-Parameters_b1-9_updated_5_25_21_drug_annotation_excluded_6_23_21.csv")
par = par.drop_duplicates("Sample General Name").set_index("Sample General Name")
# 18 columns are technical re-injections whose name carries a trailing _b/_c; a few more belong to the
# two patients the final analysis excluded.  Unmatched columns stay in the matrix (they are legitimate
# context for a batch correction) but are never evaluated: d0_covpos is 0 for them.
def key(c):
    return c if c in par.index else re.sub(r"_[a-z]$", "", c)
matched = [key(c) in par.index for c in cols]
p = par.reindex([key(c) for c in cols])
psev = p["ICU"].astype(str).str.contains("es").astype(int).to_numpy()
pd0p = ((p["day-COVID"] == "d0_Yes").to_numpy()) & np.array(matched)
prem = pd.DataFrame(P, index=cols, columns=pre["Compound Name"].to_numpy())
prem.insert(0, "batch", pb); prem.insert(1, "severe", psev); prem.insert(2, "d0_covpos", pd0p.astype(int))
prem.insert(3, "subject", p["WU-350"].to_numpy())
prem.insert(4, "age", pd.to_numeric(p["Age at Symptom onset (years)"], errors="coerce").to_numpy())
prem.insert(5, "bmi", pd.to_numeric(p["BMI"], errors="coerce").to_numpy())
prem.to_pickle(OUT / "prebatch.pkl")

# ------------------------------------------------------------------------------------------ report
rep = dict(
    deposit_shape=list(D.shape),
    deposit_d0_covpos=int(d0p.sum()),
    deposit_d0_covpos_severe=int(sev[d0p.to_numpy()].sum()),
    deposit_train_batches_1_6=int((batch[d0p.to_numpy()] <= 6).sum()),
    deposit_test_batches_7_9=int((batch[d0p.to_numpy()] >= 7).sum()),
    deposit_log2_sd_of_batch_means=round(dep_across, 4),
    deposit_log2_within_batch_sd=round(dep_within, 4),
    prebatch_shape=[int(pre.shape[0]), len(cols)],
    prebatch_d0_covpos=int(pd0p.sum()),
    prebatch_columns_without_metadata=int(len(cols) - sum(matched)),
    prebatch_d0_covpos_severe=int(psev[pd0p].sum()),
    prebatch_log2_sd_of_batch_means=round(pre_across, 4),
    prebatch_log2_within_batch_sd=round(pre_within, 4),
    rba4_combat_vs_authors_combat_max_abs_diff_log2=round(combat_maxdiff, 6),
)
for k, v in rep.items():
    print(f"{k}: {v}")
pd.Series(rep).to_json(OUT / "prepare_report.json", indent=1)
