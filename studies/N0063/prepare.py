"""N0063 (10.1371/journal.pone.0346063) -- rebuild the 283-sample combined matrix.

The paper merges three GEO series on two platforms:
  GSE27011  54 arrays (GPL6244)  36 PA   / 18 control
  GSE40888  35 arrays (GPL6244)  22 PA   / 13 control   -- 105 arrays are deposited, three per
            child (unstimulated, anti-CD3/CD28, LpA); only the 35 unstimulated arrays give the
            paper's own 22 + 13, so those are the ones taken.  The paper does not say this.
  GSE40732 194 arrays (GPL16025) 97 asthma / 97 control
          = 283 arrays, 155 PA and 128 control, which is the paper's count exactly.

GPL16025 (NimbleGen, GenBank accessions as probe IDs) carries no gene symbol.  Probes are
mapped to symbols through the GenBank accession column of the GPL6244 annotation, which is the
only mapping available from the two deposited platform tables; 31,680 of its 45,033 probes map,
giving 17,731 symbols shared with GPL6244.  166 of the paper's 179 iron-metabolism genes and
all 15 of its reported IMRDEGs are in that shared space.

Writes /data/rba4/processed/N0063/{X.npy,meta.tsv,genes.txt,imrg.txt}, X being the merged
log2 expression matrix *before* any cross-sample normalisation, i.e. the input to the steps
under test.
"""
import gzip
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0063")
OUT = Path("/data/rba4/processed/N0063")


def read_series(gse):
    """(DataFrame probes x samples, dict of sample characteristic lists, titles)."""
    head, rows = {}, []
    titles = None
    with gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k = line.split("\t")[0][1:]
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                head.setdefault(k, []).append(v)
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            rows.append(line.rstrip("\n").split("\t"))
    hdr = [x.strip('"') for x in rows[0]]
    d = pd.DataFrame(rows[1:], columns=hdr).set_index(hdr[0])
    d = d.apply(pd.to_numeric, errors="coerce")
    d.index = [str(i).strip('"') for i in d.index]
    titles = head["Sample_title"][0]
    return d, head, titles


def gpl6244_maps():
    a = pd.read_csv(RAW / "GPL6244.annot.gz", sep="\t", skiprows=27, dtype=str,
                    low_memory=False)
    a = a[a["Gene symbol"].notna()]
    sym = a["Gene symbol"].str.split("///").str[0].str.strip()
    probe2sym = dict(zip(a["ID"].astype(str), sym))
    acc2sym = {}
    for v, s in zip(a["GenBank Accession"], sym):
        if isinstance(v, str):
            for x in v.split("///"):
                acc2sym.setdefault(x.strip().split(".")[0], s)
    return probe2sym, acc2sym


def collapse(d, mapping):
    s = pd.Series({i: mapping.get(i) for i in d.index})
    d = d[s.notna().to_numpy()]
    d = d.groupby(s[s.notna()].to_numpy()).mean()          # limma avereps: mean per symbol
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    probe2sym, acc2sym = gpl6244_maps()

    d1, h1, t1 = read_series("GSE27011")
    lab1 = np.array(["control" if t.startswith("ctrl") else "PA" for t in t1])

    d2, h2, t2 = read_series("GSE40888")
    ch = h2["Sample_characteristics_ch1"]
    grp = [c for c in ch if c[0].startswith("group")][0]
    stim = [c for c in ch if c[0].startswith("stimulation")][0]
    keep2 = np.array([s.startswith("stimulation: M") for s in stim])
    lab2 = np.array(["control" if "healthy control" in g else "PA" for g in grp])

    d3, h3, t3 = read_series("GSE40732")
    ast = [c for c in h3["Sample_characteristics_ch1"] if c[0].startswith("asthma")][0]
    lab3 = np.array(["PA" if a.endswith("TRUE") else "control" for a in ast])

    d2 = d2.loc[:, d2.columns[keep2]]
    lab2 = lab2[keep2]
    g1, g2 = collapse(d1, probe2sym), collapse(d2, probe2sym)
    g3 = collapse(d3, acc2sym)
    shared = sorted(set(g1.index) & set(g2.index) & set(g3.index))
    g1, g2, g3 = g1.loc[shared], g2.loc[shared], g3.loc[shared]

    X = np.hstack([g1.to_numpy(float), g2.to_numpy(float), g3.to_numpy(float)]).T
    series = np.array(["GSE27011"] * g1.shape[1] + ["GSE40888"] * g2.shape[1]
                      + ["GSE40732"] * g3.shape[1])
    label = np.concatenate([lab1, lab2, lab3])
    sample = np.concatenate([g1.columns, g2.columns, g3.columns])
    assert len(label) == X.shape[0] == 283, X.shape

    imrg = [l.strip() for l in
            (RAW / "s001/supplementary material/S1 Table. List of IMRGs.csv")
            .read_text(errors="replace").splitlines()[1:] if l.strip()]

    meta = pd.DataFrame(dict(sample=sample, series=series, label=label,
                             y=(label == "PA").astype(int)))
    np.save(OUT / "X.npy", X)
    meta.to_csv(OUT / "meta.tsv", sep="\t", index=False)
    (OUT / "genes.txt").write_text("\n".join(shared) + "\n")
    (OUT / "imrg.txt").write_text("\n".join(imrg) + "\n")
    published_imrdeg = ["ABAT", "ACO1", "C19orf12", "PANK2", "PIEZO1", "GDF15", "MTOR",
                        "ALDH1L1", "XK", "ISCU", "MIOX", "KCNJ11", "SST", "IREB2", "KLHL3"]
    s = dict(n_samples=int(X.shape[0]), n_genes=len(shared),
             per_series={k: int((series == k).sum()) for k in dict.fromkeys(series)},
             per_series_PA={k: int(((series == k) & (label == "PA")).sum())
                            for k in dict.fromkeys(series)},
             n_PA=int((label == "PA").sum()), n_control=int((label == "control").sum()),
             n_imrg=len(imrg), n_imrg_in_matrix=len(set(imrg) & set(shared)),
             published_imrdeg_in_matrix=sum(g in shared for g in published_imrdeg),
             value_range={k: [float(np.nanmin(X[series == k])), float(np.nanmax(X[series == k]))]
                          for k in dict.fromkeys(series)},
             n_nan=int(np.isnan(X).sum()))
    print(json.dumps(s, indent=2))
    (OUT / "prepare_summary.json").write_text(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
