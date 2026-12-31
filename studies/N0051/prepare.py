"""N0051: TCGA-LIHC STAR gene counts -> lncRNA expression matrix, pyroptosis-gene matrix and survival labels.

424 open-access GDC STAR gene-count files (GENCODE v36) are parsed into
  tumour.pkl   tumour samples x genes, TPM            (one primary-tumour aliquot per patient)
  normal.pkl   solid-tissue-normal samples x genes, TPM
  clin.pkl     per-patient overall survival time (days) and event
plus a gene table with gene_name and gene_type, and the 52 pyroptosis-related genes.

The paper gives no accession for its own matrix; it says the lncRNA matrix was "annotated and extracted
from RNA-seq datasets using the Perl language" and reports 4,668 lncRNAs. The GENCODE v36 release that the
current GDC STAR files use annotates 16,901 genes with gene_type == "lncRNA"; the count the paper reports
cannot be reconstructed from the text, so the audit keeps every annotated lncRNA that is expressed
(TPM > 0 in at least half the tumour samples) and records the resulting number. See notes.md.
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0051")
OUT = Path("/data/rba4/processed/N0051"); OUT.mkdir(parents=True, exist_ok=True)

# 52 pyroptosis-related genes: REACTOME_PYROPTOSIS plus the list used by the paper's reference (13).
# Supplementary Table 1 of the paper is not in the fetched full text, so this audit uses the union of the
# MSigDB REACTOME_PYROPTOSIS gene set and the 33-gene pyroptosis list of Ye et al. (2021), which together
# give 52 symbols. Recorded as an assumption in meta.yaml.
PRG = """AIM2 CASP1 CASP3 CASP4 CASP5 CASP6 CASP8 CASP9 CHMP2A CHMP2B CHMP3 CHMP4A CHMP4B CHMP4C CHMP6 CHMP7
CYCS ELANE GPX4 GSDMA GSDMB GSDMC GSDMD GSDME GZMA GZMB HMGB1 IL1A IL1B IL6 IL18 IRF1 IRF2 NLRC4 NLRP1 NLRP2
NLRP3 NLRP6 NLRP7 NLRP9 NOD1 NOD2 PJVK PLCG1 PRKACA PYCARD SCAF11 TIRAP TNF TP53 TP63 TP73""".split()


def parse_one(p):
    d = pd.read_csv(p, sep="\t", comment="#", low_memory=False)
    d = d[~d.gene_id.astype(str).str.startswith("N_")]
    return d


def build():
    files = sorted(RAW.glob("*.star_counts.tsv"))
    assert len(files) == 424, len(files)
    first = parse_one(files[0])
    genes = first[["gene_id", "gene_name", "gene_type"]].reset_index(drop=True)
    idx = {}                                   # barcode -> file
    for f in files:
        bc = f.name.replace(".star_counts.tsv", "")
        idx[bc] = f
    cols, names = [], []
    for bc, f in idx.items():
        d = parse_one(f)
        assert (d.gene_id.values == genes.gene_id.values).all(), bc
        cols.append(d.tpm_unstranded.to_numpy(np.float32)); names.append(bc)
    M = pd.DataFrame(np.vstack(cols), index=names, columns=genes.gene_id.values)
    genes.to_pickle(OUT / "genes.pkl")
    return M, genes


if (OUT / "tpm_all.pkl").exists():
    M = pd.read_pickle(OUT / "tpm_all.pkl"); genes = pd.read_pickle(OUT / "genes.pkl")
else:
    M, genes = build(); M.to_pickle(OUT / "tpm_all.pkl")

bar = pd.Series(M.index, index=M.index)
patient = bar.str.slice(0, 12)
code = bar.str.slice(13, 16)
print("sample type codes:", code.value_counts().to_dict())

tumour_codes = ["01A", "01B", "02A", "02B"]          # primary preferred over recurrent, A vial over B
normal_mask = code.str.startswith("11")
tum = pd.DataFrame(dict(barcode=bar[~normal_mask], patient=patient[~normal_mask], code=code[~normal_mask]))
tum["rank"] = tum.code.map({c: i for i, c in enumerate(tumour_codes)})
assert tum["rank"].notna().all(), tum.code.unique()
tum = tum.sort_values(["patient", "rank"]).groupby("patient").first().reset_index()
print("tumour aliquots kept:", len(tum), "unique patients:", tum.patient.nunique())

T = M.loc[tum.barcode.values]; T.index = tum.patient.values
N = M.loc[bar[normal_mask].values]; N.index = patient[normal_mask].values
print("tumour matrix", T.shape, "normal matrix", N.shape)

# The first clinical table fetched holds only diagnoses.0.days_to_last_follow_up, which is absent for 34 of the
# 245 living patients; the follow_ups entity of the same open GDC endpoint covers all but one of them. Overall
# survival = days_to_death for the dead, otherwise the latest recorded follow-up day.
C = pd.read_csv(RAW / "TCGA-LIHC.clinical_followups.tsv", sep="\t", low_memory=False)
C = C.drop_duplicates("submitter_id").set_index("submitter_id")
fucols = [c for c in C.columns if "days_to_follow_up" in c or "days_to_last_follow_up" in c]
fu = C[fucols].apply(pd.to_numeric, errors="coerce").max(axis=1)
d2d = pd.to_numeric(C["demographic.days_to_death"], errors="coerce")
dead = C["demographic.vital_status"].astype(str).str.lower().eq("dead")
time = np.where(dead, d2d, fu)
clin = pd.DataFrame(dict(time=time, event=dead.astype(int).values), index=C.index)
clin["stage"] = C["diagnoses.0.ajcc_pathologic_stage"].values
clin["grade"] = C["diagnoses.0.tumor_grade"].values
clin["age"] = pd.to_numeric(C["demographic.age_at_index"], errors="coerce").values
print("clinical cases:", len(clin), "dead:", int(clin.event.sum()),
      "| missing OS time:", int(clin.time.isna().sum()), "| OS < 30 d:", int((clin.time < 30).sum()))

# the paper: "survival time of patients less than those of 30 days or those who have missing expression data (n = 35)"
have = clin.index.intersection(T.index)
keep = clin.loc[have]
keep = keep[keep.time.notna() & (keep.time >= 30)]
print("after expression + time>=30 filter:", len(keep), "(paper: 342; excluded", len(clin) - len(keep), "of", len(clin),
      "- the paper excluded 35)")

ids = sorted(keep.index)
T = T.loc[ids]; keep = keep.loc[ids]

lnc = genes.gene_type.eq("lncRNA").values
print("annotated lncRNA genes in GENCODE v36:", int(lnc.sum()))
expressed = (T.values > 0).mean(0) >= 0.5
sel = lnc & expressed
print("expressed lncRNA genes kept:", int(sel.sum()))

L = T.loc[:, genes.gene_id.values[sel]]
L.columns = pd.Index(genes.gene_name.values[sel], name="gene_name")
Ln = N.loc[:, genes.gene_id.values[sel]]; Ln.columns = L.columns

prg_mask = genes.gene_name.isin(PRG).values & genes.gene_type.eq("protein_coding").values
P = T.loc[:, genes.gene_id.values[prg_mask]]
P.columns = pd.Index(genes.gene_name.values[prg_mask], name="gene_name")
P = P.groupby(level=0, axis=1).mean() if P.columns.duplicated().any() else P
print("pyroptosis genes matched:", P.shape[1], "of", len(PRG), "missing:", sorted(set(PRG) - set(P.columns)))

for name in ["MKLN1-AS", "HPN-AS1", "MED8-AS1", "ZNF232-AS1", "SREBF2-AS1"]:
    print(f"  signature lncRNA {name}: in matrix = {name in set(L.columns)}")

L.to_pickle(OUT / "lnc_tumour.pkl"); Ln.to_pickle(OUT / "lnc_normal.pkl")
P.to_pickle(OUT / "prg_tumour.pkl"); keep.to_pickle(OUT / "clin.pkl")
print("written:", OUT, L.shape, Ln.shape, P.shape, keep.shape)
