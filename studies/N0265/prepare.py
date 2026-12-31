"""N0265 (doi:10.3390/cells9081820): identify the 229 samples of Table 1 and check which of them have
processed methylation values in GEO.

Table 1 of the paper lists eight series with a sample count and an "Exemplary Identifier in This Work":

    Healthy blood: cfDNA        GSE110185   cf_Moss_x                            8
    Healthy blood: cfDNA        GSE122126   cfDNA_NCF_pool_x                     2
    Healthy blood: PBMCs        GSE130748   PBMC_x                              37
    Healthy blood: whole blood  GSE77056    blood_x                             24
    HCC: solid tumour           GSE77269    HCC_2_x                             20
    HCC: solid tumour           GSE99036    Hepatocellular carcinoma YSHxxx     15
    HCC: cfDNA                  GSE129374   cfDNA_603xxxx_Cirrhosis_with_HCC    22
    Healthy blood: whole blood  GSE40279    GEO Accession (GSM989xxx)          101

The two cfDNA rows have their accessions interchanged: "cfDNA_NCF_pool_A/B" are the two no-colorectal-finding
pools of GSE110185 (which holds six arrays in all and only those two NCF pools), while "cf_Moss" is Moss et
al., GSE122126, whose healthy cfDNA consists of exactly eight pooled arrays (old/young x male/female, two
replicates each).  Reading the table that way makes every per-series count in Table 1 reproducible and
removes the "8 listed but 6 deposited" discrepancy noted at triage.

This script writes the resulting sample list and records, per series, whether GEO serves processed values.
It does not build a matrix: see meta.yaml for the reason code.
"""
import gzip, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0265")
OUT = Path("/data/rba4/processed/N0265"); OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "GSE110185": "GSE110185_series_matrix.txt.gz",
    "GSE122126": "GSE122126-GPL21145_series_matrix.txt.gz",
    "GSE130748": "GSE130748_series_matrix.txt.gz",
    "GSE77056": "GSE77056_series_matrix.txt.gz",
    "GSE77269": "GSE77269_series_matrix.txt.gz",
    "GSE99036": "GSE99036_series_matrix.txt.gz",
    "GSE129374": "GSE129374_series_matrix.txt.gz",
    "GSE40279": "GSE40279_series_matrix.txt.gz",
}
TABLE1 = {"GSE110185": 2, "GSE122126": 8, "GSE130748": 37, "GSE77056": 24,
          "GSE77269": 20, "GSE99036": 15, "GSE129374": 22, "GSE40279": 101}
GROUP = {"GSE110185": "healthy cfDNA", "GSE122126": "healthy cfDNA", "GSE130748": "PBMC",
         "GSE77056": "whole blood", "GSE77269": "HCC solid tumour", "GSE99036": "HCC solid tumour",
         "GSE129374": "HCC cfDNA", "GSE40279": "whole blood"}
CANCER = {"HCC solid tumour", "HCC cfDNA"}


def header(path):
    """Sample metadata and the declared data row count, without reading the table."""
    rows, nrow = {}, None
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_"):
                k = line.split("\t", 1)[0][1:]
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                rows.setdefault(k, []).append(v)
            elif line.startswith("!series_matrix_table_begin"):
                break
    ids = rows["Sample_geo_accession"][0]; n = len(ids); out = {}
    for k, vs in rows.items():
        for i, v in enumerate(vs):
            if len(v) != n: continue
            if k.startswith("Sample_characteristics"):
                for j, cell in enumerate(v):
                    if ":" in cell:
                        key = "ch_" + cell.split(":", 1)[0].strip().lower()
                        out.setdefault(key, [""] * n)[j] = cell.split(":", 1)[1].strip()
            else:
                out[f"{k}_{i}"] = v
    M = pd.DataFrame(out, index=ids)
    nrow = int(pd.to_numeric(M["Sample_data_row_count_0"], errors="coerce").max()) \
        if "Sample_data_row_count_0" in M.columns else -1
    return M, nrow


def select(gse, M):
    t = M.get("Sample_title_0", pd.Series("", index=M.index))
    if gse == "GSE110185":          # the two no-colorectal-finding cfDNA pools
        return M.index[t.str.contains("NCF_pool", na=False)]
    if gse == "GSE122126":          # Moss et al.: the eight pooled healthy cfDNA arrays
        return M.index[t.str.match(r"cfDNA_(old|young)_(male|female)_pool_rep\d", na=False)]
    if gse == "GSE130748":
        return M.index
    if gse == "GSE77056":           # "We used the non-addict samples."
        return M.index[M["ch_sample group"] == "Healthy control"]
    if gse == "GSE77269":           # primary HCC tumours (not adjacent normal, not PVTT)
        return M.index[M["ch_tissue"] == "Primary tumor"]
    if gse == "GSE99036":           # "Hepatocellular carcinoma YSHxxx"
        return M.index[t.str.startswith("Hepatocellular carcinoma", na=False)]
    if gse == "GSE129374":          # "we used the samples from patients with tumours (n = 22)"
        return M.index[M["ch_disease state"] == "Cirrhosis_with_HCC"]
    if gse == "GSE40279":           # "We used only the data of patients younger than 49"
        age = pd.to_numeric(M["ch_age (y)"] if "ch_age (y)" in M.columns else M.filter(like="ch_age").iloc[:, 0],
                            errors="coerce")
        return M.index[age < 49]
    raise ValueError(gse)


def main():
    rows, avail = [], []
    for gse, fn in FILES.items():
        M, nrow = header(RAW / fn)
        ids = select(gse, M)
        print(f"{gse:10s} arrays {len(M):4d}  selected {len(ids):4d}  (Table 1: {TABLE1[gse]:3d})  "
              f"processed rows per array in the series matrix: {nrow}", flush=True)
        avail.append((gse, len(M), len(ids), TABLE1[gse], nrow, nrow > 0))
        for s in ids:
            rows.append((s, gse, GROUP[gse], int(GROUP[gse] in CANCER), nrow > 0))
    S = pd.DataFrame(rows, columns=["sample", "series", "group", "cancer", "values_in_geo"]).set_index("sample")
    A = pd.DataFrame(avail, columns=["series", "arrays", "selected", "table1", "data_rows", "values_in_geo"])
    S.to_csv(OUT / "cohort.tsv", sep="\t"); A.to_csv(OUT / "availability.tsv", sep="\t", index=False)
    print()
    print(S.groupby(["group", "values_in_geo"]).size().to_string())
    print()
    print(f"identified {len(S)} of the 229 samples; processed values available for "
          f"{int(S.values_in_geo.sum())}, missing for {int((~S.values_in_geo).sum())}")
    print("wrote", OUT / "cohort.tsv", OUT / "availability.tsv")


if __name__ == "__main__":
    main()
