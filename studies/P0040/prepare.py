"""P0040: GSE85217 expression + Cavalli Table S1 clinical -> the 487-patient matrix that goes INTO the screening step.

Inputs (both public, see downloads.tsv):
  GSE85217_M_exp_763_MB_SubtypeStudy_TaylorLab.txt.gz  normalised log2 expression, 21641 ENSG genes x 763 samples
  1-s2.0-S1535610817302015-mmc2.xlsx                   Cavalli et al. 2017 Table S1, clinical data of the same 763 samples

The paper took the same two objects from the GlioVis portal ("obtained from the publicly available GlioVis portal
and originated from the Cavalli et al. dataset"). MYC/MYCN focal amplification, which the paper derived itself from
the GSE85218 methylation arrays with conumee, is not recoverable from any public table and is absent here; see meta.yaml.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/P0040"); OUT = Path("/data/rba4/processed/P0040"); OUT.mkdir(parents=True, exist_ok=True)

# ---- clinical -------------------------------------------------------------------------------------------------
cl = pd.read_excel(RAW / "cavalli_suppl/1-s2.0-S1535610817302015-mmc2.xlsx", header=1)
cl.columns = [c.strip() for c in cl.columns]
cl = cl.rename(columns={"Met status (1 Met, 0 M0)": "met", "OS (years)": "os", "Dead": "dead"})
cl = cl[["Study_ID", "Age", "Gender", "histology", "met", "dead", "os", "Subgroup", "Subtype"]]

# Paper: "< 21 years"; "Individuals lacking age, molecular subgroup, metastatic status, histological subtype,
# amplification status (MYC/MYCN), or survival information were excluded, yielding a final analytic cohort of 487".
# Requiring age, subgroup, metastatic status and survival (time + status) reproduces exactly 487 patients and the
# counts of Table 1; histology is *not* complete in those 487 (85 missing here, 84 missing in Table 1), so LCA is
# coded as an indicator with missing = non-LCA.
keep = cl.dropna(subset=["Age", "Subgroup", "met", "dead", "os"])
keep = keep[keep.Age < 21].copy()
assert len(keep) == 487, len(keep)
keep = keep.sort_values("Study_ID").reset_index(drop=True)

keep["age_lt3"] = (keep.Age < 3).astype(float)
keep["lca"] = (keep.histology == "LCA").astype(float)
for g in ["Group3", "Group4", "WNT"]:                       # SHH is the reference level, as in the paper's Table 2
    keep["sg_" + g] = (keep.Subgroup == g).astype(float)
keep["time"] = keep.os.astype(float)
keep["event"] = keep.dead.astype(float)

# ---- expression -----------------------------------------------------------------------------------------------
E = pd.read_csv(RAW / "GSE85217_M_exp_763_MB_SubtypeStudy_TaylorLab.txt.gz", sep="\t", index_col=0)
ann = E.iloc[:, :4]
E = E.iloc[:, 4:]
assert E.shape == (21641, 763), E.shape
E = E[keep.Study_ID.tolist()]                                # 21641 x 487, columns in the clinical order
bad = E.isna().any(axis=1) | (E.std(axis=1, ddof=1) == 0)              # "genes with missing or invariant values were removed"
E = E[~bad]
X = E.T                                                      # samples x genes, values already log2 and normalised

meta = keep.set_index("Study_ID")
meta.to_csv(OUT / "clinical.tsv", sep="\t")
X.to_pickle(OUT / "expr.pkl")
ann.loc[E.index].to_csv(OUT / "gene_annotation.tsv", sep="\t")

print("samples", X.shape[0], "genes", X.shape[1], "dropped genes", int(bad.sum()))
print("events", int(meta.event.sum()), "median OS (years)", round(float(meta.time.median()), 3))
print("age<3", int(meta.age_lt3.sum()), "M+", int(meta.met.sum()), "LCA", int(meta.lca.sum()))
print("subgroup", meta.Subgroup.value_counts().to_dict())
print("sex", meta.Gender.value_counts(dropna=False).to_dict())
