"""N0234 (doi:10.3389/fgene.2022.994208): TCGA-KIRC STAR counts -> the basement-membrane matrix and labels.

The paper's input is "the clinical information ... and RNA sequences of 539 kidney renal cell carcinomas
(KIRCs) and 72 normal kidney samples from the TCGA database", restricted to the 224 basement-membrane-related
genes it took "During prior reviews" from Jayadev et al. 2022, and the entire set is then "randomly assigned to
a test set or a training set with a ratio of 1:1".

The paper deposits its gene list as Supplementary Material S4, which PMC does not serve for this article (the
PMC record carries <restricted-by>pmc</restricted-by>) and which no public endpoint reached during this audit
returned. The list is therefore taken from the cited source itself: bmBASE, the authors-of-the-source's own
public database (https://bmbase.manchester.ac.uk/, "222 BM zone human genes", downloaded without a login),
whose three evidence categories are exactly the three the paper describes - confirmed protein localisation to
the BM zone, confirmed localisation of components, and prediction from protein-interaction data or
BM-protein-cleaving protease activity. It holds **222** genes against the paper's 224; the 2-gene difference
is recorded as an assumption, and all eight genes of the published signature (COL4A4, FREM1, CSPG4, COL4A5,
ITGB6, ADAMTS14, MMP17, THBS4) are in it.

Reconstruction choices the paper does not state, recorded as assumptions:
  * the matrix is the UCSC Xena GDC mirror of the GDC STAR gene counts for TCGA-KIRC, log2(count + 1);
  * GENCODE v36 gene types come from the annotation already parsed for studies/N0051 (same release, same
    gene_id strings as the Xena file, asserted below);
  * one primary-tumour aliquot per patient (01A preferred over 01B) and every solid-tissue-normal aliquot
    (11A) as the reference panel for the tumour-versus-normal screen;
  * counts are expressed as log2(CPM + 1); TPM would have been closer to the paper's likely input but the
    Xena hub rate-limited every attempt to download TCGA-KIRC.star_tpm.tsv.gz during this audit. CPM uses
    only each sample's own library size, so it is a per-sample transform and not a fitted step.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0234")
OUT = Path("/data/rba4/processed/N0234")
OUT.mkdir(parents=True, exist_ok=True)
ANNOT = Path("/data/rba4/processed/N0051/genes.pkl")
BM = RAW / "bm/bm222.xlsx"

SIGNATURE = ["COL4A4", "FREM1", "CSPG4", "COL4A5", "ITGB6", "ADAMTS14", "MMP17", "THBS4"]

bm = pd.read_excel(BM, sheet_name="Localization evidence", header=8)
bm = bm[bm["Gene symbol"].notna()]
bmrg = bm["Gene symbol"].astype(str).str.strip().tolist()
assert len(bmrg) == len(set(bmrg)) == 222, len(bmrg)

genes = pd.read_pickle(ANNOT)
d = pd.read_csv(RAW / "TCGA-KIRC.star_counts.tsv.gz", sep="\t", index_col=0)
assert d.shape == (60660, 610), d.shape
assert list(d.index) == list(genes.gene_id), "the Xena matrix and the GENCODE v36 annotation disagree"

counts = np.power(2.0, d.to_numpy(np.float64)) - 1.0
pc = (genes.gene_type == "protein_coding").to_numpy()
M = pd.DataFrame(counts[pc], index=genes.gene_name[pc].to_numpy(), columns=d.columns).groupby(level=0).sum()

code = pd.Series(M.columns, index=M.columns).str.slice(13, 16)
rank = {"01A": 0, "01B": 1}
tum = pd.DataFrame(dict(sample=M.columns, code=code.to_numpy()))
tum = tum[tum.code.isin(rank)].copy()
tum["patient"] = tum["sample"].str.slice(0, 12)
tum["rank"] = tum.code.map(rank)
tum = tum.sort_values(["patient", "rank"]).groupby("patient", as_index=False).first()
normal = [c for c in M.columns if c[13:16] == "11A"]

surv = pd.read_csv(RAW / "TCGA-KIRC.survival.tsv.gz", sep="\t").set_index("sample")
tum = tum.join(surv[["OS.time", "OS"]], on="sample")
tum = tum[(tum["OS.time"].notna()) & (tum["OS.time"] > 0)].reset_index(drop=True)


def log_cpm(cols):
    A = M[cols].T.to_numpy(float)
    return pd.DataFrame(np.log2(A / A.sum(1, keepdims=True) * 1e6 + 1.0), index=cols, columns=M.index)


present = [g for g in bmrg if g in set(M.index)]
T = log_cpm(tum["sample"].tolist())[present]
N = log_cpm(normal)[present]

T.to_pickle(OUT / "tumour.pkl")
N.to_pickle(OUT / "normal.pkl")
tum.assign(time=tum["OS.time"], event=tum["OS"]).to_csv(OUT / "clin.tsv", sep="\t", index=False)
pd.Series(bmrg, name="gene").to_csv(OUT / "bmrg.tsv", sep="\t", index=False)

info = dict(
    n_samples_in_file=int(d.shape[1]),
    sample_type_codes=pd.Series(pd.Series(d.columns).str.slice(13, 16)).value_counts().to_dict(),
    n_tumour=int(len(tum)), published_n_tumour=539,
    n_normal=int(len(normal)), published_n_normal=72,
    n_events=int(tum.OS.sum()),
    follow_up_days=dict(median=float(np.median(tum["OS.time"])), max=float(tum["OS.time"].max())),
    n_bmrg=len(bmrg), published_n_bmrg=224, n_bmrg_in_matrix=int(len(present)),
    signature_genes_present={g: bool(g in set(present)) for g in SIGNATURE},
    bm_source=dict(url="https://documents.manchester.ac.uk/display.aspx?DocID=57554",
                   page="https://bmbase.manchester.ac.uk/",
                   label='"Download this data as an Excel spreadsheet", beside "222 BM zone human genes"',
                   categories=bm["Category"].value_counts().to_dict()),
    assumptions=[
        "the 224 BM-related genes of the paper are replaced by the 222 of the cited source's own public "
        "database (bmBASE); the paper's Supplementary Material S4 is not served by PMC for this article",
        "one primary-tumour aliquot per patient, 01A preferred over 01B; OS.time > 0 required",
        "all 11A solid-tissue-normal aliquots form the reference panel of the tumour-versus-normal screen",
        "counts are expressed as log2(CPM + 1); the paper does not state its normalisation and the Xena TPM "
        "file could not be downloaded (HTTP 429 on every attempt)",
    ],
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1, default=str))
print(json.dumps(info, indent=1, default=str))
