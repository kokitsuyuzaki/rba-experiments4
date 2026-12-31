"""N0208 (doi:10.1007/s12672-026-04505-3): merge the eight GEO lung-adenocarcinoma series by gene symbol.

The paper merged the expression matrices of eight GEO series, harmonised the merged matrix with ComBat and
then used GSE32863 as the training set and the other seven series as validation.  Table 1 of the paper fixes
the sample counts per series; this script reproduces that cohort from the series matrices and writes

    /data/rba4/processed/N0208/merged.pkl    samples x genes, log2 scale, one row per sample
    /data/rba4/processed/N0208/samples.tsv   sample id, series, label (1 = LUAD, 0 = normal lung)

Probe -> gene symbol comes from the GEO platform annotations (GPL570, GPL96, GPL6884 .annot, GPL13497 SOFT).
Where several probes map to the same symbol their log2 values are averaged; the paper does not say how it
collapsed probes, so this is recorded as an assumption in meta.yaml.
"""
import gzip, re, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0208")
OUT = Path("/data/rba4/processed/N0208"); OUT.mkdir(parents=True, exist_ok=True)

# series -> (platform, published normal count, published LUAD count) from Table 1 of the paper
TABLE1 = {
    "GSE118370": ("GPL570", 6, 6), "GSE136043": ("GPL13497", 5, 5), "GSE140797": ("GPL13497", 7, 7),
    "GSE10072": ("GPL96", 49, 58), "GSE32863": ("GPL6884", 58, 58), "GSE31210": ("GPL570", 20, 226),
    "GSE30219": ("GPL570", 14, 293), "GSE7670": ("GPL96", 26, 26),
}
TRAIN_SERIES = "GSE32863"


def platform_map(gpl):
    """probe id -> gene symbol."""
    if gpl == "GPL13497":
        path, idc, symc = RAW / "GPL13497_family.soft.gz", "ID", "GENE_SYMBOL"
    else:
        path, idc, symc = RAW / f"{gpl}.annot.gz", "ID", "Gene symbol"
    out = {}
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!platform_table_begin"):
                hdr = next(h).rstrip("\n").split("\t"); i, j = hdr.index(idc), hdr.index(symc)
                for line in h:
                    if line.startswith("!platform_table_end"): break
                    f = line.rstrip("\n").split("\t")
                    if len(f) <= max(i, j): continue
                    s = f[j].strip()
                    if s and s != "---" and "///" not in s: out[f[i].strip()] = s
                break
    assert out, gpl
    return out


def read_series(gse):
    """Return (expression DataFrame samples x probes, metadata DataFrame)."""
    path = RAW / f"{gse}_series_matrix.txt.gz"
    meta, hdr = {}, None
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!Sample_"):
                k = line.split("\t", 1)[0][1:]
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                meta.setdefault(k, []).append(v)
            elif line.startswith("!series_matrix_table_begin"):
                hdr = [x.strip().strip('"') for x in next(h).rstrip("\n").split("\t")]
                break
    X = pd.read_csv(path, sep="\t", comment="!", skiprows=0, header=None, names=hdr,
                    skip_blank_lines=True, low_memory=False, engine="c",
                    skipfooter=0, quotechar='"', on_bad_lines="skip")
    X = X[X[hdr[0]].notna() & ~X[hdr[0]].astype(str).str.startswith("!")]
    X = X.set_index(hdr[0]).apply(pd.to_numeric, errors="coerce")
    ids = meta["Sample_geo_accession"][0]
    X = X[[c for c in ids if c in X.columns]]
    M = pd.DataFrame({"geo": ids}).set_index("geo")
    for k, vs in meta.items():
        for n, v in enumerate(vs):
            if len(v) == len(ids): M[f"{k}_{n}"] = v
    return X.T, M


def label_of(gse, M):
    """1 = tumour / lung adenocarcinoma, 0 = normal lung, NaN = not used by the paper."""
    txt = M.apply(lambda r: " | ".join(str(x).lower() for x in r), axis=1)
    if gse == "GSE7670":
        # 26 tumour and 26 normal of the 66 arrays: the adenocarcinoma pairs only (cell lines, large-cell
        # cancer and the two commercial normal lungs are not adenocarcinoma / paired normal lung)
        y = pd.Series(np.nan, index=M.index)
        y[txt.str.contains("tumor part of adenocarcinoma")] = 1
        y[txt.str.contains("adjacent normal part of adenocarcinoma")] = 0
        return y
    if gse == "GSE30219":
        # Table 1 counts every tumour of this series as "lung adenocarcinoma" (293) against 14 non-tumoral
        # lungs; the series in fact holds several histologies.  The paper's own grouping is reproduced here
        # and the discrepancy is recorded in meta.yaml.
        return pd.Series(np.where(txt.str.contains("non tumoral lung|histology: ntl"), 0.0, 1.0), index=M.index)
    norm = txt.str.contains(
        r"adjacent non-tumor|non-tumor lung|normal lung|tissue: normal tissue|lung  normal tissue|"
        r"normal lung tissue|tissue: normal lung", regex=True)
    tum = txt.str.contains(
        r"adenocarcinoma|tumor tissue|primary lung tumor|lung adenocarcinoma|primary lung adenocarcinoma",
        regex=True)
    y = pd.Series(np.nan, index=M.index)
    y[tum & ~norm] = 1
    y[norm] = 0
    return y


def main():
    frames, rows, maps = {}, [], {}
    for gse, (gpl, n_norm, n_tum) in TABLE1.items():
        if gpl not in maps: maps[gpl] = platform_map(gpl)
        X, M = read_series(gse)
        y = label_of(gse, M)
        keep = y.notna()
        X, y = X.loc[keep.index[keep]], y[keep]
        got = (int((y == 0).sum()), int((y == 1).sum()))
        print(f"{gse:10s} {gpl:9s} arrays={len(M):4d} used={len(y):4d} normal={got[0]:3d} luad={got[1]:3d} "
              f"(Table 1: {n_norm}/{n_tum})", flush=True)
        if got != (n_norm, n_tum):
            # GSE7670 holds 27 adenocarcinoma tumour/adjacent-normal pairs (the 54 arrays marked
            # "Reanalyzed by: GSE60486"); Table 1 of the paper lists 26/26 and does not say which pair was
            # dropped, so all 27 pairs are kept and the two extra samples are recorded in meta.yaml.
            print(f"           NOTE {gse}: reconstructed {got}, Table 1 says {(n_norm, n_tum)}")
        # collapse probes to gene symbols (mean of log2 values)
        sym = pd.Series(X.columns.map(maps[gpl].get), index=X.columns)
        X = X.loc[:, sym.notna().values]
        V = X.values.astype(float)
        if np.nanmax(V) > 100:            # series matrices on the linear scale -> log2 (per-value transform)
            V = np.log2(np.clip(V, 1, None))
            print(f"           log2-transformed {gse}")
        X = pd.DataFrame(V, index=X.index, columns=sym[X.columns].values)
        X = X.T.groupby(level=0).mean().T
        frames[gse] = X
        for s in X.index: rows.append((s, gse, int(y[s])))
    genes = sorted(set.intersection(*[set(f.columns) for f in frames.values()]))
    print("common gene symbols:", len(genes))
    Z = pd.concat([f[genes] for f in frames.values()])
    S = pd.DataFrame(rows, columns=["sample", "series", "label"]).set_index("sample").loc[Z.index]
    # drop genes that are missing anywhere
    ok = ~Z.isna().any(axis=0)
    Z = Z.loc[:, ok.values]
    print("after dropping genes with missing values:", Z.shape)
    print("samples:", len(Z), "LUAD:", int(S.label.sum()), "normal:", int((S.label == 0).sum()))
    Z.to_pickle(OUT / "merged.pkl")
    S.to_csv(OUT / "samples.tsv", sep="\t")
    print("wrote", OUT / "merged.pkl", OUT / "samples.tsv")


if __name__ == "__main__":
    main()
