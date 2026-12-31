"""N0266 - build the merged keratoconus matrix from the three deposited GEO count tables.

Paper: Identification of Important Genes of Keratoconus and Construction of the Diagnostic Model
(Genetics Research 2022, PMC9484959).  Table 1 of the paper fixes the cohort:

    GSE151631  26 samples   7 normal  19 KC
    GSE77938   50 samples  25 normal  25 KC
    -------------------------------------------- merged training set: 76 = 32 Ctrl + 44 KC
    GSE112155  20 samples  10 normal  10 KC      external validation

Inputs (all under /data/rba4/raw/N0266, provenance in studies/N0266/downloads.tsv):
    GSE151631_Raw.counts.csv.gz             gene SYMBOL x 26
    GSE77938_discovery_gene_counts.txt.gz   Ensembl gene id x 16
    GSE77938_replication_gene_counts.txt.gz Ensembl gene id x 34
    GSE77938_annotations.gff3.gz            the series' own Ensembl -> symbol map
    GSE112155_counts_table.txt.gz           Ensembl gene id x 20, carries hgnc_symbol

Group assignment is read off the sample names and checked against the series matrices:
    GSE151631  DN*/LE*  = control (4 + 3 = 7),  KC*/KJ* = keratoconus (7 + 12 = 19)
    GSE77938   KR_*     = non-KTCN (25),        KC_*    = KTCN (25)
    GSE112155  Con_*    = control (10),         KC_*    = keratoconus (10)
The GSE151631 assignment is an inference from the sample names, because the deposited count
table's columns carry site codes while the series matrix carries only "Control n" /
"Keratoconus patient n".  It is checked three ways: the counts 4+3=7 and 7+12=19 reproduce
Table 1 exactly, and they reproduce the series summary's "7 African American, 12 Middle
Eastern subjects, and 7 controls" (KC* = the Baltimore African American patients, KJ* = the
Riyadh Middle Eastern patients, DN*/LE* = the Florida eye-bank donors).

Writes /data/rba4/processed/N0266/{merged.npz, validation.npz, genes.txt, samples.tsv}.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0266")
OUT = Path("/data/rba4/processed/N0266")
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- readers
def read_gse151631() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Symbol-indexed counts for the 26 GSE151631 corneas."""
    df = pd.read_csv(RAW / "GSE151631_Raw.counts.csv.gz", index_col=0)
    df.index.name = "symbol"
    ctrl = [c for c in df.columns if c.startswith(("DN", "LE"))]
    case = [c for c in df.columns if c.startswith(("KC", "KJ"))]
    assert len(ctrl) == 7 and len(case) == 19, (len(ctrl), len(case))
    assert set(ctrl) | set(case) == set(df.columns)
    y = pd.Series({**{c: 0 for c in ctrl}, **{c: 1 for c in case}})[df.columns]
    batch = pd.Series("GSE151631", index=df.columns)
    return df, y, batch


def ensembl_to_symbol() -> dict[str, str]:
    """Ensembl gene id -> symbol, from the gff3 the GSE77938 authors deposited."""
    m: dict[str, str] = {}
    pat = re.compile(r"ID=(ENSG\d+);Name=([^;]+);")
    with gzip.open(RAW / "GSE77938_annotations.gff3.gz", "rt") as fh:
        for line in fh:
            f = line.split("\t")
            if len(f) > 8 and f[2] == "gene":
                hit = pat.search(f[8])
                if hit:
                    m[hit.group(1)] = hit.group(2)
    return m


def read_gse77938(id2sym: dict[str, str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Symbol-indexed counts for the 50 GSE77938 corneas (discovery + replication)."""
    parts, sub = [], {}
    for name, tag in (("discovery", "discovery"), ("replication", "replication")):
        d = pd.read_csv(RAW / f"GSE77938_{name}_gene_counts.txt.gz", sep="\t", index_col=0)
        parts.append(d)
        sub.update({c: tag for c in d.columns})
    df = pd.concat(parts, axis=1, join="inner")
    assert df.shape[1] == 50, df.shape
    df.index = [id2sym.get(i, i) for i in df.index]
    df.index.name = "symbol"
    ctrl = [c for c in df.columns if c.startswith("KR_")]
    case = [c for c in df.columns if c.startswith("KC_")]
    assert len(ctrl) == 25 and len(case) == 25, (len(ctrl), len(case))
    y = pd.Series({**{c: 0 for c in ctrl}, **{c: 1 for c in case}})[df.columns]
    batch = pd.Series("GSE77938", index=df.columns)
    return df, y, batch, pd.Series(sub)[df.columns]


def read_gse112155() -> tuple[pd.DataFrame, pd.Series]:
    """Symbol-indexed counts for the 20 GSE112155 corneas (external validation)."""
    df = pd.read_csv(RAW / "GSE112155_counts_table.txt.gz", sep="\t", index_col=0)
    sym = df.pop("hgnc_symbol")
    for drop in ("entrezgene", "gene_biotype"):
        df.pop(drop)
    df.index = sym.astype(str).values
    df.index.name = "symbol"
    df = df[~df.index.isin(["nan", ""])]
    ctrl = [c for c in df.columns if c.startswith("Con_")]
    case = [c for c in df.columns if c.startswith("KC_")]
    assert len(ctrl) == 10 and len(case) == 10, (len(ctrl), len(case))
    y = pd.Series({**{c: 0 for c in ctrl}, **{c: 1 for c in case}})[df.columns]
    return df, y


# --------------------------------------------------------------------------- transforms
def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per symbol; duplicate symbols are summed (they are split count rows)."""
    df = df[~df.index.isin(["", "nan", "-"])]
    return df.groupby(level=0).sum()


def log_cpm(counts: np.ndarray) -> np.ndarray:
    """log2(CPM + 1).  Depends on one sample's own library size only, so not a fitted step."""
    lib = counts.sum(1, keepdims=True)
    return np.log2(counts / np.where(lib > 0, lib, 1) * 1e6 + 1.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    id2sym = ensembl_to_symbol()
    a, ya, ba = read_gse151631()
    b, yb, bb, sub = read_gse77938(id2sym)
    v, yv = read_gse112155()
    a, b, v = collapse(a), collapse(b), collapse(v)

    common = sorted(set(a.index) & set(b.index))
    merged = pd.concat([a.loc[common], b.loc[common]], axis=1)
    y = pd.concat([ya, yb])[merged.columns]
    batch = pd.concat([ba, bb])[merged.columns]
    substudy = pd.concat([pd.Series("GSE151631", index=a.columns), sub])[merged.columns]

    # Library-size normalisation is per sample; the low-expression filter below is label-free
    # and is computed once over all 76 samples, held identical in every condition (meta.yaml
    # noted_not_audited).  It is a deviation from inductive evaluation, not a supervised leak.
    X = log_cpm(merged.values.astype(float).T)                      # samples x genes
    cpm = merged.values.astype(float) / np.maximum(merged.values.sum(0), 1) * 1e6
    keep = (cpm > 1).sum(1) >= int(0.20 * merged.shape[1])
    genes = np.asarray(common)[keep]
    X = X[:, keep]

    vg = [g for g in genes if g in set(v.index)]
    Xv = log_cpm(v.loc[vg].values.astype(float).T)

    np.savez_compressed(
        OUT / "merged.npz", X=X, y=y.values.astype(int),
        batch=(batch.values == "GSE77938").astype(int), genes=genes,
        samples=np.asarray(merged.columns), substudy=np.asarray(substudy.values),
    )
    np.savez_compressed(
        OUT / "validation.npz", X=Xv, y=yv.values.astype(int),
        genes=np.asarray(vg), samples=np.asarray(v.columns),
    )
    (OUT / "genes.txt").write_text("\n".join(genes))
    pd.DataFrame({"sample": merged.columns, "group": np.where(y.values == 1, "KC", "Ctrl"),
                  "series": batch.values, "substudy": substudy.values}).to_csv(
        OUT / "samples.tsv", sep="\t", index=False)

    check = {
        "n_samples_merged": int(X.shape[0]),
        "n_KC": int((y.values == 1).sum()),
        "n_Ctrl": int((y.values == 0).sum()),
        "per_series": {"GSE151631": {"KC": int(ya.sum()), "Ctrl": int((ya == 0).sum())},
                       "GSE77938": {"KC": int(yb.sum()), "Ctrl": int((yb == 0).sum())}},
        "paper_table1": {"GSE151631": [7, 19], "GSE77938": [25, 25], "merged": [32, 44]},
        "cohort_matches_table1": bool(
            (y.values == 1).sum() == 44 and (y.values == 0).sum() == 32
            and ya.sum() == 19 and yb.sum() == 25),
        "n_genes_symbols_in_both_series": len(common),
        "n_genes_after_expression_filter": int(X.shape[1]),
        "n_validation_samples": int(Xv.shape[0]),
        "n_validation_genes_shared": len(vg),
        "ensembl_symbol_map_entries": len(id2sym),
    }
    (HERE / "prepare_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
