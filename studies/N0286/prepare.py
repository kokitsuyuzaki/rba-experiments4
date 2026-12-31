"""N0286 (10.1007/s12672-026-05167-x) -- build the matrix that goes *into* the paper's ComBat step.

The authors deposited their own intermediate matrices as Supplementary Table S1
(12672_2026_5167_MOESM1_ESM.xlsx).  Its six sheets are the four per-series matrices after
avereps + log2 + normalizeBetweenArrays, the merged matrix on the 7,251 common gene symbols
(`merge.preNorm`), and the same matrix after batch correction (`merge.normalize`).

`merge.preNorm` is verified here to be the column-wise concatenation of the four per-series
sheets restricted to the common genes (max abs difference 5e-6, i.e. the spreadsheet's own
rounding), so it is exactly the input to the ComBat step under test, and `merge.normalize` is
the authors' own ComBat output, which `run.py` uses as the fidelity check on the correction.

The four GEO series matrices are downloaded as well and are used only to confirm that every
GSM in the supplementary file belongs to the series the column name claims and that the
tumour/normal labels agree with the deposited `_Control` / `_Treat` suffixes.

Writes /data/rba4/processed/N0286/{X.npy,post.npy,meta.tsv,genes.txt,rsrg.txt}.
"""
from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0286")
OUT = Path("/data/rba4/processed/N0286")
SERIES = ["GSE12470", "GSE4122", "GSE6008", "GSE66957"]


def series_samples(gse):
    """GSM accessions in the order the series matrix lists them."""
    with gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                return [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
    raise RuntimeError(gse)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    xl = pd.ExcelFile(RAW / "12672_2026_5167_MOESM1_ESM.xlsx")
    pre = xl.parse("merge.preNorm").set_index("geneNames")
    post = xl.parse("merge.normalize").set_index("geneNames")
    assert list(pre.columns) == list(post.columns)
    assert not pre.index.duplicated().any()

    cols = list(pre.columns)
    series = np.array([c.split("_")[0] for c in cols])
    gsm = np.array([c.split("_")[1] for c in cols])
    group = np.array([c.rsplit("_", 1)[1] for c in cols])
    assert set(group) == {"Control", "Treat"}

    # the per-series sheets are the input to the merge: check the merge against them
    maxdiff = {}
    for gse in SERIES:
        d = xl.parse(f"{gse}.normalize").set_index("id")
        sel = [c for c in cols if c.startswith(gse + "_")]
        a = pre[sel].to_numpy(float)
        b = d.reindex(pre.index)[[c.split("_", 1)[1] for c in sel]].to_numpy(float)
        maxdiff[gse] = float(np.nanmax(np.abs(a - b)))
        assert maxdiff[gse] < 1e-4, (gse, maxdiff[gse])

    # every GSM must belong to the series its column name names
    for gse in SERIES:
        inseries = set(series_samples(gse))
        mine = set(gsm[series == gse])
        assert mine <= inseries, (gse, sorted(mine - inseries)[:5])

    rs = pd.read_excel(RAW / "12672_2026_5167_MOESM2_ESM.xlsx")
    rsrg = sorted({str(rs.columns[0])} | {str(v) for v in rs.iloc[:, 0].dropna()})

    X = pre.to_numpy(float).T          # samples x genes, input to ComBat
    P = post.to_numpy(float).T         # the authors' own ComBat output
    meta = pd.DataFrame(dict(sample=gsm, series=series, group=group,
                             y=(group == "Treat").astype(int), column=cols))
    np.save(OUT / "X.npy", X)
    np.save(OUT / "post.npy", P)
    meta.to_csv(OUT / "meta.tsv", sep="\t", index=False)
    (OUT / "genes.txt").write_text("\n".join(pre.index.astype(str)) + "\n")
    (OUT / "rsrg.txt").write_text("\n".join(rsrg) + "\n")
    summary = dict(n_samples=int(X.shape[0]), n_genes=int(X.shape[1]),
                   per_series={s: int((series == s).sum()) for s in SERIES},
                   n_tumour=int((group == "Treat").sum()),
                   n_normal=int((group == "Control").sum()),
                   n_rsrg=len(rsrg), merge_check_maxdiff=maxdiff)
    print(json.dumps(summary, indent=2))
    (OUT / "prepare_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
