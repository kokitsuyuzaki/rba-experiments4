"""N0084: GSE226636 raw counts -> the matrix that goes INTO enONE, with the authors' own cohort assignment.

Nothing fitted happens here. The released code (Zenodo 10.5281/zenodo.10068529, enONE-paper, Data/metadata.csv)
carries the assignment of the 61 aging-cohort subjects to the discovery cohort (35) and the validation cohort
(26) that the paper reports but GEO does not, together with the processing batch (A-F); both are copied here so
that condition A0 can use the authors' own split. A library's GEO column is `<sample.id>.<assay>`.

The rRNA and TEC gene lists come from the same annotation the authors name, Ensembl GRCh38.94.
"""
import gzip
import re
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/N0084"), Path("/data/rba4/processed/N0084")
SRC = Path("/data/rba4/src/N0084/enONE-paper/thereallda-enONE-paper-25b90d5/Data/metadata.csv")
OUT.mkdir(parents=True, exist_ok=True)


def biotypes():
    f = OUT / "gene_biotype.tsv"
    if not f.exists():
        rows = []
        with gzip.open(RAW / "Homo_sapiens.GRCh38.94.gtf.gz", "rt") as h:
            for line in h:
                if line[0] == "#":
                    continue
                p = line.split("\t")
                if p[2] != "gene":
                    continue
                g = re.search(r'gene_id "([^"]+)"', p[8]); b = re.search(r'gene_biotype "([^"]+)"', p[8])
                if g and b:
                    rows.append((g.group(1), b.group(1)))
        pd.DataFrame(rows, columns=["gene", "biotype"]).to_csv(f, sep="\t", index=False)
    return pd.read_csv(f, sep="\t")


def build():
    C = pd.read_csv(RAW / "GSE226636_Counts.csv.gz", index_col=0)
    meta = pd.read_csv(SRC)
    meta["column"] = meta["sample.id"].astype(str) + "." + meta["assay"].astype(str)
    missing = [c for c in meta["column"] if c not in C.columns]
    assert not missing, missing
    C = C[meta["column"].tolist()]
    meta["age_group"] = [c.split(".")[0] for c in meta["condition"]]
    C.to_pickle(OUT / "counts.pkl")
    meta.to_csv(OUT / "libraries.tsv", sep="\t", index=False)
    return C, meta


if __name__ == "__main__":
    if not (OUT / "counts.pkl").exists() or "--force" in sys.argv:
        C, meta = build()
    else:
        C, meta = pd.read_pickle(OUT / "counts.pkl"), pd.read_csv(OUT / "libraries.tsv", sep="\t")
    bt = biotypes()
    sub = meta.drop_duplicates("sample.id")
    print("counts", C.shape, "libraries", len(meta), "subjects", len(sub))
    print("cohort", sub["cohort.group"].value_counts().to_dict(), "(paper: discovery 35, validation 26)")
    print("age", sub["age"].min(), "-", sub["age"].max(), "| sex", sub["sex"].value_counts().to_dict(),
          "| batches", sub["batch"].nunique())
    kinds = pd.Series([("spike" if g.startswith("FB") else "synthetic" if g.startswith("Syn") else "human")
                       for g in C.index]).value_counts().to_dict()
    print("genes", kinds)
    print("rRNA/TEC genes in the matrix:",
          int(bt[bt.biotype.isin(["rRNA", "TEC"])].gene.isin(C.index).sum()))
