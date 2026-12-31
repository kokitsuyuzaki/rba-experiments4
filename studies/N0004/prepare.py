"""N0004 (doi:10.1016/j.csbj.2022.07.022): GSE10072 -> a samples x genes matrix with tumour/normal labels.

Table 1 of the paper gives this dataset as 107 samples, 12,937 genes, 58:49 per class. The sample count and the
class sizes are reproduced exactly from the GEO series matrix; the gene count is not, because the paper does not
say which annotation it collapsed the 22,283 GPL96 probe sets with. The current GEO GPL96 annotation gives 13,101
symbols when a probe set annotated to several genes keeps its first symbol (12,502 if such probes are dropped),
which brackets the published 12,937 — recorded here as an assumption, not fixed to match.

Preprocessing follows "Data preprocessing": low-expression genes (< 0.1 in all samples) removed, then quantile
normalisation of the whole matrix (`preprocessCore`, as in the released Chunk03 for microarray data). The paper
started from the CEL files and ran RMA; the GEO series matrix is used instead and is already on a log2 scale.
"""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0004"); OUT = Path("/data/rba4/processed/N0004"); OUT.mkdir(parents=True, exist_ok=True)


def series_matrix(path):
    rows, meta = [], {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                p = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
                meta.setdefault(p[0], []).append(p[1:])
        hdr = [x.strip().strip('"') for x in next(f).rstrip("\n").split("\t")]
        for line in f:
            if line.startswith("!series_matrix_table_end"):
                break
            rows.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")])
    return pd.DataFrame(rows, columns=hdr).set_index(hdr[0]).apply(pd.to_numeric, errors="coerce"), meta


def gpl_symbols(path):
    rows = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                break
        h = next(f).rstrip("\n").split("\t"); i, j = h.index("ID"), h.index("Gene symbol")
        for line in f:
            if line.startswith("!platform_table_end"):
                break
            p = line.rstrip("\n").split("\t")
            if len(p) > j:
                rows.append((p[i], p[j]))
    s = pd.Series(dict(rows))
    return s[(s != "") & s.notna()].str.split("///").str[0].str.strip()


def quantile_normalise(A):
    """preprocessCore::normalize.quantiles on a genes x samples matrix."""
    o = np.argsort(np.argsort(A, axis=0, kind="stable"), axis=0)
    ref = np.sort(A, axis=0).mean(1)
    return ref[o]


expr, meta = series_matrix(RAW / "GSE10072_series_matrix.txt.gz")
src = np.array(meta["!Sample_source_name_ch1"][0])
assert expr.shape == (22283, 107), expr.shape
y = np.array([1 if "Adenocarcinoma" in s else 0 for s in src])          # 1 = lung adenocarcinoma
assert y.sum() == 58 and (y == 0).sum() == 49, np.bincount(y)          # Table 1: 58:49

sym = gpl_symbols(RAW / "GPL96.annot.gz")
g = sym.reindex(expr.index).dropna()
e = expr.loc[g.index]
low = int((e.max(1) < 0.1).sum())                                      # "genes with low expression ... (threshold < 0.1)"
e = e.loc[e.max(1) >= 0.1]; g = g.loc[e.index]
rank = e.mean(1).groupby(g.values).rank(ascending=False, method="first")
keep = rank[rank == 1].index
G = e.loc[keep]; G.index = g.loc[keep].values; G = G.sort_index()

Q = pd.DataFrame(quantile_normalise(G.values), index=G.index, columns=G.columns)
X = Q.T                                                                 # samples x genes
X.to_pickle(OUT / "expr.pkl")
pd.DataFrame(dict(sample=X.index, y=y, source=src)).to_csv(OUT / "labels.tsv", sep="\t", index=False)

info = dict(accession="GSE10072", n_samples=int(X.shape[0]), n_probes=22283, n_genes=int(X.shape[1]),
            n_genes_published=12937, n_probes_with_symbol=int(len(sym.reindex(expr.index).dropna())),
            n_low_expression_removed=low,
            class_counts=dict(adenocarcinoma=int(y.sum()), normal=int((y == 0).sum())),
            value_range=[float(np.nanmin(X.values)), float(np.nanmax(X.values))],
            assumptions=["GEO series matrix used instead of RMA from the CEL files",
                         "a probe set annotated to several genes keeps its first symbol; a gene keeps the "
                         "highest-mean probe set; this gives 13101 genes against the published 12937"])
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
