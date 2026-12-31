"""P0085: GSE31210 + GSE13213 + GSE72094 series matrices -> samples x common genes, labels and batch.

This reproduces `geo_data_preparation.py` of the released repository
(https://github.com/SibelKervanci/nsclc-driver-mutation-classification) up to, but not including, the
median imputation, the ComBat harmonisation and the top-2000-variance filter: those three steps are the
ones under audit and have to be fitted inside the pipeline, so the matrix saved here is the one that
goes *into* them. The released script itself also writes this state ("expr_raw_all_genes.parquet ...
imputation ve ComBat ONCESI ham hal"), so the audited input is the authors' own pre-selection matrix.

Steps, in the released script's order:
  - probe -> gene symbol with the platform annotation (first symbol of a "///" list), probes of the same
    gene averaged;
  - labels from the sample characteristics (GSE31210 "gene alteration status"; GSE13213 "egfr status" /
    "k-ras status"; GSE72094 "egfr_status" / "kras_status"), unlabelled samples dropped;
  - genes intersected across the three cohorts;
  - samples stacked, cohort kept as the batch.
The 11 ALK-fusion samples of GSE31210 are dropped here, as the released classifier does, leaving n = 774.

For GSE72094 the released code reads the GPL15048 annotation out of GPL15048_family.soft.gz; only the
platform table at the head of that file is used, so the reader stops at !platform_table_end.
"""
import gzip, io
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/P0085"), Path("/data/rba4/processed/P0085")
OUT.mkdir(parents=True, exist_ok=True)

ANNOT = {"GSE31210": "GPL570.annot.gz", "GSE13213": "GPL6480.annot.gz",
         "GSE72094": "GPL15048_family.soft.gz"}


def load_annotation(path):
    """probe id -> gene symbol, from the !platform_table_begin/end block of a GEO annotation or SOFT file."""
    rows, header = [], None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "!platform_table_begin":
                header = next(f).rstrip("\n").split("\t")
                continue
            if line.strip() == "!platform_table_end":
                break
            if header is not None:
                rows.append(line.rstrip("\n").split("\t"))
    df = pd.DataFrame(rows, columns=header).set_index(header[0])
    col = next(c for c in df.columns if "gene" in c.lower() and "symbol" in c.lower())
    m = df[col].replace("", np.nan).dropna().astype(str).str.split("///").str[0].str.strip()
    return m[~m.isin(["", "---", "NA", "nan"])]


def parse_matrix(path):
    """expr (probe x sample) and {sample: {characteristic: value}} from a series matrix file."""
    text = gzip.open(path, "rt", encoding="utf-8", errors="replace").read().split("\n")
    ids = [s.strip().strip('"') for s in
           next(l for l in text if l.startswith("!Sample_geo_accession")).split("\t")[1:]]
    meta = {s: {} for s in ids}
    for line in (l for l in text if l.startswith("!Sample_characteristics_ch1")):
        for sid, v in zip(ids, [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]):
            if ": " in v:
                k, val = v.split(": ", 1)
                meta[sid].setdefault(k.strip().lower(), val.strip())
    s = text.index("!series_matrix_table_begin") + 1
    e = text.index("!series_matrix_table_end")
    expr = pd.read_csv(io.StringIO("\n".join(text[s:e])), sep="\t", index_col=0, low_memory=False)
    expr.columns = [c.strip('"') for c in expr.columns]
    expr.index = expr.index.astype(str)
    return expr, meta


def label_gse31210(c):
    return {"EGFR mutation +": "EGFR", "KRAS mutation +": "KRAS", "EML4-ALK fusion +": "ALK",
            "ALK-fusion +": "ALK", "EGFR/KRAS/ALK -": "TN"}.get(c.get("gene alteration status", ""))


def label_gse13213(c):
    egfr, kras = c.get("egfr status", "").lower(), c.get("k-ras status", "").lower()
    if egfr == "mut":
        return "EGFR"
    if kras == "mut":
        return "KRAS"
    return "TN" if egfr == "wt" and kras == "wt" else None


def label_gse72094(c):
    egfr, kras = c.get("egfr_status", "").lower(), c.get("kras_status", "").lower()
    if egfr == "mut" and kras == "wt":
        return "EGFR"
    if kras == "mut" and egfr == "wt":
        return "KRAS"
    return "TN" if egfr == "wt" and kras == "wt" else None


EXTRACT = {"GSE31210": label_gse31210, "GSE13213": label_gse13213, "GSE72094": label_gse72094}


def main():
    per_cohort, labels = {}, {}
    for gse, extract in EXTRACT.items():
        mapping = load_annotation(RAW / ANNOT[gse])
        expr, meta = parse_matrix(RAW / f"{gse}_series_matrix.txt.gz")
        common = expr.index.intersection(mapping.index)
        g = expr.loc[common].copy()
        g["gene"] = mapping.loc[common].values
        g = g.groupby("gene").mean()                                  # probes of one gene averaged
        lab = {f"{gse}_{s}": extract(c) for s, c in meta.items() if extract(c) and s in expr.columns}
        g.columns = [f"{gse}_{s}" for s in g.columns]
        per_cohort[gse] = g[list(lab)]
        labels.update(lab)
        print(f"{gse}: {expr.shape[0]} probes -> {g.shape[0]} genes, {len(lab)} labelled of {len(meta)}, "
              f"{pd.Series(list(lab.values())).value_counts().to_dict()}", flush=True)

    genes = sorted(set.intersection(*(set(df.index) for df in per_cohort.values())))
    X = pd.concat([df.loc[genes].T for df in per_cohort.values()], axis=0).astype(float)
    meta = pd.DataFrame({"label": pd.Series(labels).loc[X.index],
                         "batch": [i.split("_")[0] for i in X.index]}, index=X.index)
    print(f"common genes {len(genes)}  combined {X.shape}  NaN {int(X.isna().sum().sum())}")
    print(meta.groupby(["batch", "label"]).size().to_dict())

    keep = meta["label"] != "ALK"
    print(f"dropping {int((~keep).sum())} ALK samples -> n = {int(keep.sum())}")
    X, meta = X[keep], meta[keep]
    assert len(X) == 774, len(X)
    assert dict(meta.label.value_counts()) == {"TN": 366, "EGFR": 219, "KRAS": 189}, \
        meta.label.value_counts().to_dict()

    X.to_pickle(OUT / "expr_raw.pkl")
    meta.to_csv(OUT / "meta.tsv", sep="\t")
    print(f"saved {X.shape}, NaN {int(X.isna().sum().sum())}, "
          f"batches {meta.batch.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
