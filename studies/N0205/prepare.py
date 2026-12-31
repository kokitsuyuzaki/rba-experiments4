"""N0205 (doi:10.1186/s12920-024-01916-5): TCGA-HNSC STAR counts -> an mRNA matrix and overall-survival labels.

The paper's input is "494 data files containing HNSCC transcriptome data and clinical characteristics data from
the TCGA database", with "Patients with missing clinical information, such as survival data, ... excluded" and
"Ensembl IDs ... converted to official gene symbols using the R language ... and the 'limma' package. The RNA
was then categorized, resulting in 18,192 mRNAs."

Reconstruction, with the choices the paper does not state recorded as assumptions:
  * the matrix is the UCSC Xena GDC mirror of the GDC STAR gene counts for TCGA-HNSC, log2(count + 1);
  * GENCODE v36 gene types come from the annotation already parsed for studies/N0051 (the same release and the
    same gene_id strings as the Xena file, asserted below); "mRNA" is read as gene_type == "protein_coding";
  * gene_ids sharing a symbol are summed, and a gene is kept if it has a non-zero count in more than a quarter
    of the samples, which leaves 18,091 against the paper's 18,192;
  * one primary-tumour aliquot per patient (01A preferred over 01B), patients with no overall-survival record
    or OS.time = 0 dropped;
  * counts are expressed as log2(CPM + 1). TPM would have been closer to the paper's likely input but the Xena
    hub rate-limited every attempt to download TCGA-HNSC.star_tpm.tsv.gz during this audit; CPM uses only each
    sample's own library size, so it is a per-sample transform and not a fitted step.

The 19 cuproptosis genes are the list of the paper's own reference [11] (Bai et al., Front Immunol 2022,
PMC9701814), which names them in full: "cuproptosis-related genes were collected from the available online
literatures, including NFE2L2, NLRP3, ATP7A, ATP7B, SLC31A1, FDX1, LIAS, LIPT1, LIPT2, DLD, DLAT, PDHA1, PDHB,
MTF1, GLS, CDKN2A, DBT, GCSH, and DLST". The 602 m6A regulators the paper took from RM2Target are *not*
reconstructible: the database serves its tables only through an undocumented POST API and the paper deposits no
list, so the m6A half of the co-expression filter cannot be reproduced (see notes.md).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0205")
OUT = Path("/data/rba4/processed/N0205")
OUT.mkdir(parents=True, exist_ok=True)
ANNOT = Path("/data/rba4/processed/N0051/genes.pkl")      # GENCODE v36, gene_id / gene_name / gene_type

CUPROPTOSIS = ["NFE2L2", "NLRP3", "ATP7A", "ATP7B", "SLC31A1", "FDX1", "LIAS", "LIPT1", "LIPT2", "DLD",
               "DLAT", "PDHA1", "PDHB", "MTF1", "GLS", "CDKN2A", "DBT", "GCSH", "DLST"]
assert len(CUPROPTOSIS) == 19

genes = pd.read_pickle(ANNOT)
d = pd.read_csv(RAW / "TCGA-HNSC.star_counts.tsv.gz", sep="\t", index_col=0)
assert d.shape == (60660, 566), d.shape
assert list(d.index) == list(genes.gene_id), "the Xena matrix and the GENCODE v36 annotation disagree"

counts = np.power(2.0, d.to_numpy(np.float64)) - 1.0
pc = (genes.gene_type == "protein_coding").to_numpy()
M = pd.DataFrame(counts[pc], index=genes.gene_name[pc].to_numpy(), columns=d.columns).groupby(level=0).sum()
keep = (M.to_numpy() > 0).mean(1) > 0.25
M = M[keep]

# --- samples ---------------------------------------------------------------------------------------
surv = pd.read_csv(RAW / "TCGA-HNSC.survival.tsv.gz", sep="\t").set_index("sample")
code = pd.Series(M.columns, index=M.columns).str.slice(13, 16)
rank = {"01A": 0, "01B": 1}
tum = pd.DataFrame(dict(sample=M.columns, code=code.to_numpy()))
tum = tum[tum.code.isin(rank)]
tum["patient"] = tum["sample"].str.slice(0, 12)
tum["rank"] = tum.code.map(rank)
tum = tum.sort_values(["patient", "rank"]).groupby("patient", as_index=False).first()
tum = tum.join(surv[["OS.time", "OS"]], on="sample")
tum = tum[(tum["OS.time"].notna()) & (tum["OS.time"] > 0)].reset_index(drop=True)

X = M[tum["sample"].tolist()].T                                # samples x genes, raw counts
lib = X.to_numpy().sum(1, keepdims=True)
L = pd.DataFrame(np.log2(X.to_numpy() / lib * 1e6 + 1.0), index=tum["sample"].to_numpy(), columns=X.columns)

L.to_pickle(OUT / "expr.pkl")
tum.assign(time=tum["OS.time"], event=tum["OS"]).to_csv(OUT / "clin.tsv", sep="\t", index=False)
pd.Series(CUPROPTOSIS, name="gene").to_csv(OUT / "cuproptosis.tsv", sep="\t", index=False)

info = dict(
    n_samples_in_file=int(d.shape[1]), n_genes_in_file=int(d.shape[0]),
    n_protein_coding_symbols=int((pd.Series(genes.gene_name[pc]).nunique())),
    n_mrna_kept=int(L.shape[1]), published_n_mrna=18192,
    n_patients=int(len(tum)), published_n_patients=494,
    n_events=int(tum.OS.sum()),
    follow_up_days=dict(median=float(np.median(tum["OS.time"])), max=float(tum["OS.time"].max())),
    sample_type_codes=pd.Series(pd.Series(d.columns).str.slice(13, 16)).value_counts().to_dict(),
    cuproptosis=dict(n=len(CUPROPTOSIS), present=int(sum(g in set(L.columns) for g in CUPROPTOSIS)),
                     missing=[g for g in CUPROPTOSIS if g not in set(L.columns)]),
    m6a_regulators="NOT RECONSTRUCTIBLE: 602 regulators from RM2Target, no list deposited by the paper and the "
                   "database exposes its tables only through an undocumented POST API",
    assumptions=[
        "mRNA = GENCODE v36 gene_type 'protein_coding'; gene_ids sharing a symbol are summed",
        "a gene is kept if its count is non-zero in more than 25% of samples (18,091 kept, paper reports 18,192)",
        "counts are expressed as log2(CPM + 1); the paper does not state its normalisation and the Xena TPM "
        "file could not be downloaded (HTTP 429 on every attempt)",
        "one primary-tumour aliquot per patient, 01A preferred over 01B; OS.time > 0 required",
    ],
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1, default=str))
print(json.dumps(info, indent=1, default=str))
