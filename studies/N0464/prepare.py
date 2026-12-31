"""N0464 (doi:10.3390/genes17070830): build the 168-sample merged training matrix that goes INTO ComBat.

The paper merges GSE43292 (GPL6244, 32 atheroma plaques and 32 macroscopically intact tissues from the same
32 patients) with GSE100927 (GPL17077, 69 atherosclerotic and 35 control artery samples) on the gene symbols
the two platforms share, and reports 17,573 shared genes. Both series deposit log2 values already
(RMA for GSE43292; LOWESS against a virtual median chip for GSE100927), which is the input the paper's
"Raw expression matrices were imported and preprocessed using Python (pandas, version 2.0.3)" sentence
describes; no further normalisation is applied here, because none is described.

Probe-to-gene collapsing is not specified by the paper. The mean of the probes mapping to a symbol is used,
and the resulting shared-gene count is checked against the paper's 17,573.

Writes /data/rba4/processed/N0464/{expr.pkl, samples.tsv}: expr is 168 samples x shared genes.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0464")
OUT = Path("/data/rba4/processed/N0464")


def series_matrix(path):
    """The expression table of a GEO series matrix file, plus its !Sample_ header lines."""
    op = gzip.open if str(path).endswith(".gz") else open
    head, rows = {}, []
    with op(path, "rt", errors="ignore") as f:
        intable = False
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            if intable:
                rows.append(line.rstrip("\n").split("\t"))
            elif line.startswith("!series_matrix_table_begin"):
                intable = True
            elif line.startswith("!Sample_"):
                k = line.split("\t", 1)[0][1:]
                head.setdefault(k, []).append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
    cols = [c.strip('"') for c in rows[0][1:]]
    idx = [r[0].strip('"') for r in rows[1:]]
    X = np.array([[np.nan if v in ("", "null", "NA") else float(v) for v in r[1:]] for r in rows[1:]])
    return pd.DataFrame(X, index=idx, columns=cols), head


def platform_table(path, id_col="ID", sym_col="Gene symbol"):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                break
        t = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)
    t = t[t.columns[t.columns.isin([id_col, sym_col])]].dropna()
    return dict(zip(t[id_col].astype(str), t[sym_col].astype(str)))


def collapse(expr, mapping):
    """Probe rows -> gene rows by the mean of the probes carrying that symbol.

    A probe annotated with several symbols ("A /// B") contributes to each of them. That rule, and not the
    stricter one of dropping such probes, is what reproduces the paper's shared-gene count: expanding gives
    17,574 shared symbols against the paper's 17,573, dropping gives 16,433 and keeping only the first symbol
    16,911. The paper states neither rule, so the count is the evidence.
    """
    rows, names = [], []
    for i, v in zip(expr.index, (str(mapping.get(str(i), "")).strip() for i in expr.index)):
        if not v or v == "---":
            continue
        for s in ([x.strip() for x in v.split("///")] if "///" in v else [v]):
            if s:
                rows.append(i); names.append(s)
    g = expr.loc[rows].groupby(np.asarray(names)).mean()
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e1, h1 = series_matrix(RAW / "GSE43292_series_matrix.txt.gz")
    e2, h2 = series_matrix(RAW / "GSE100927_series_matrix.txt.gz")
    print("GSE43292 probes x samples", e1.shape, " GSE100927", e2.shape)

    tis1 = [v for row in h1["Sample_characteristics_ch1"] for v in [row] if any("tissue:" in x for x in row)][0]
    y1 = np.array(["AS" if "Atheroma plaque" in t else "Control" for t in tis1])
    patient = np.array([re.search(r"patient: (\d+)", t).group(1)
                        for row in h1["Sample_characteristics_ch1"] if "patient:" in row[0] for t in row])
    tis2 = [row for row in h2["Sample_characteristics_ch1"] if any("tissue:" in x for x in row)][0]
    y2 = np.array(["Control" if "Control" in t else "AS" for t in tis2])
    print("GSE43292", pd.Series(y1).value_counts().to_dict(), "(paper: 32 AS, 32 control)")
    print("GSE100927", pd.Series(y2).value_counts().to_dict(), "(paper: 69 AS, 35 control)")

    g1 = collapse(e1, platform_table(RAW / "GPL6244.annot.gz", "ID", "Gene symbol"))
    g2 = collapse(e2, platform_table(RAW / "GPL17077.txt", "ID", "GENE_SYMBOL"))
    print("genes after collapsing:", g1.shape[0], g2.shape[0])
    shared = sorted(set(g1.index) & set(g2.index))
    print("shared genes:", len(shared), "(paper: 17,573)")

    X = pd.concat([g1.loc[shared].T, g2.loc[shared].T])
    s = pd.DataFrame(dict(
        sample=list(e1.columns) + list(e2.columns),
        series=["GSE43292"] * e1.shape[1] + ["GSE100927"] * e2.shape[1],
        label=list(y1) + list(y2),
        patient=list("GSE43292_" + patient) + ["GSE100927_" + c for c in e2.columns],
    ))
    assert len(X) == len(s) == 168, len(X)
    assert not X.isna().any().any(), "missing values in the merged matrix"
    print("merged", X.shape, pd.Series(s.label).value_counts().to_dict(), "(paper: 101 AS, 67 control)")
    X.to_pickle(OUT / "expr.pkl")
    s.to_csv(OUT / "samples.tsv", sep="\t", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
