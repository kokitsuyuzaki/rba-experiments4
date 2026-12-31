"""N0028 (doi:10.3389/fimmu.2024.1472354): GEO series matrices -> the combined OP matrix, the labels and the CBI
differential-expression gene list.

The paper's classifier works on "the combined datasets of GSE56815 and GSE56814" (71 low-BMD / osteoporosis cases
and 82 high-BMD controls = 153 samples). The two series sit on different platforms (GPL96, 22,283 probe sets;
GPL5175, 22,011 transcript clusters), so they can only be merged through gene symbols; the paper does not state
how probes were collapsed or how many genes the merged matrix has, so this script records its choice as an
assumption: probes are mapped with the GEO platform annotation, a gene keeps the probe with the highest mean
expression inside its own series, and the merged matrix keeps the symbols present in both platforms.

Also written here, because they come from a *different* cohort and are therefore not part of the leak:
  - the GSE83148 (chronic HBV infection, 122 cases / 6 controls) differential-expression list, P<0.05 and
    |logFC|>1, which the paper intersects with the OP list;
  - the two external validation cohorts GSE7429 (GPL96) and GSE7158 (GPL570) on the merged gene space.
"""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rba4.steps import limma_p

RAW = Path("/data/rba4/raw/N0028"); OUT = Path("/data/rba4/processed/N0028"); OUT.mkdir(parents=True, exist_ok=True)


def series_matrix(path):
    """Expression table plus the !Sample_characteristics_ch1 lines of a GEO series matrix."""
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
    d = pd.DataFrame(rows, columns=hdr).set_index(hdr[0]).apply(pd.to_numeric, errors="coerce")
    return d, meta


def characteristic(meta, key):
    for block in meta.get("!Sample_characteristics_ch1", []):
        if all(str(v).lower().startswith(key) for v in block):
            return [str(v).split(":", 1)[1].strip() for v in block]
    raise KeyError(key)


def gpl_annot(path, id_col="ID", sym_col="Gene symbol"):
    """ID -> gene symbol from a GEO .annot.gz platform annotation."""
    rows = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                break
        hdr = next(f).rstrip("\n").split("\t")
        i, j = hdr.index(id_col), hdr.index(sym_col)
        for line in f:
            if line.startswith("!platform_table_end"):
                break
            p = line.rstrip("\n").split("\t")
            if len(p) > j:
                rows.append((p[i], p[j]))
    s = pd.Series(dict(rows))
    return s[(s != "") & (s.notna())]


def collapse(expr, sym):
    """One row per gene symbol: the probe with the highest mean expression (assumption, see the docstring)."""
    g = sym.reindex(expr.index).dropna()
    g = g[~g.str.contains("///", na=False)]                 # drop probes annotated to several genes
    e = expr.loc[g.index]
    order = e.mean(1).groupby(g.values).rank(ascending=False, method="first")
    keep = order[order == 1].index
    out = e.loc[keep]; out.index = g.loc[keep].values
    return out.sort_index()


def to_log2(d, name):
    """GEO series differ in scale; put everything on log2."""
    if np.nanmax(d.values) > 100:
        print(f"  {name}: linear scale (max {np.nanmax(d.values):.0f}), log2-transformed")
        return np.log2(d.clip(lower=1))
    return d


# ---------------------------------------------------------------- platform annotations
sym96 = gpl_annot(RAW / "GPL96.annot.gz")
sym570 = gpl_annot(RAW / "GPL570.annot.gz")
s5175 = pd.read_csv(RAW / "GPL5175_symbol.tsv.gz", sep="\t", dtype=str).dropna()
sym5175 = pd.Series(s5175.Symbol.values, index=s5175.ID.values)
sym5175 = sym5175[sym5175 != ""]

# ---------------------------------------------------------------- the combined OP dataset
e15, m15 = series_matrix(RAW / "GSE56815_series_matrix.txt.gz")
e14, m14 = series_matrix(RAW / "GSE56814_series_matrix.txt.gz")
b15 = characteristic(m15, "bone mineral density")
b14 = characteristic(m14, "bone mineral density")
assert e15.shape == (22283, 80) and e14.shape == (22011, 73), (e15.shape, e14.shape)
assert pd.Series(b15).value_counts().to_dict() == {"high BMD": 40, "low BMD": 40}, pd.Series(b15).value_counts()
assert pd.Series(b14).value_counts().to_dict() == {"high BMD": 42, "low BMD": 31}, pd.Series(b14).value_counts()

c15 = collapse(to_log2(e15, "GSE56815"), sym96)
c14 = collapse(to_log2(e14, "GSE56814"), sym5175)
genes = c15.index.intersection(c14.index)
X = pd.concat([c15.loc[genes].T, c14.loc[genes].T])                      # samples x genes
y = np.array([1 if v == "low BMD" else 0 for v in list(b15) + list(b14)])  # 1 = osteoporosis (low BMD)
batch = np.array([0] * e15.shape[1] + [1] * e14.shape[1])
assert X.shape[0] == 153 and y.sum() == 71 and (y == 0).sum() == 82, (X.shape, y.sum())

# ---------------------------------------------------------------- the CBI (GSE83148) differential genes
e83, m83 = series_matrix(RAW / "GSE83148_series_matrix.txt.gz")
t83 = [t for t in m83["!Sample_title"][0]]
grp = np.array([0 if "normal" in t.lower() or "control" in t.lower() or "health" in t.lower() else 1 for t in t83])
if grp.sum() not in (122,):   # fall back to the characteristics field
    ch = characteristic(m83, "disease state") if "disease state" else None
    grp = np.array([0 if "normal" in str(v).lower() or "health" in str(v).lower() else 1 for v in ch])
assert grp.sum() == 122 and (grp == 0).sum() == 6, np.bincount(grp)
c83 = collapse(to_log2(e83, "GSE83148"), sym570)
A83 = c83.T.values
p83 = limma_p(A83, grp)
lfc83 = A83[grp == 1].mean(0) - A83[grp == 0].mean(0)
deg83 = pd.Series(c83.index[(p83 < 0.05) & (np.abs(lfc83) > 1)])

# ---------------------------------------------------------------- external validation cohorts
ext = {}
for g, annot, key in [("GSE7429", sym96, "bone mineral density"), ("GSE7158", sym570, None)]:
    e, m = series_matrix(RAW / f"{g}_series_matrix.txt.gz")
    c = collapse(to_log2(e, g), annot)
    try:
        lab = characteristic(m, key) if key else None
    except KeyError:
        lab = None
    if lab is None:                              # GSE7158 carries the group in the sample title
        lab = [t for t in m["!Sample_title"][0]]
    ext[g] = dict(n=int(e.shape[1]), labels=list(lab), genes_shared=int(len(c.index.intersection(genes))))
    c.loc[c.index.intersection(genes)].T.to_pickle(OUT / f"{g}.pkl")

# ---------------------------------------------------------------- save
X.to_pickle(OUT / "combined.pkl")
pd.DataFrame(dict(sample=X.index, y=y, batch=batch)).to_csv(OUT / "labels.tsv", sep="\t", index=False)
deg83.to_csv(OUT / "deg_GSE83148.tsv", sep="\t", index=False, header=["gene"])

info = dict(
    n_samples=int(X.shape[0]), n_genes_merged=int(X.shape[1]),
    n_genes_GSE56815_collapsed=int(c15.shape[0]), n_genes_GSE56814_collapsed=int(c14.shape[0]),
    class_counts=dict(osteoporosis_low_BMD=int(y.sum()), control_high_BMD=int((y == 0).sum())),
    per_series=dict(GSE56815=pd.Series(b15).value_counts().to_dict(), GSE56814=pd.Series(b14).value_counts().to_dict()),
    GSE83148=dict(n_cases=int(grp.sum()), n_controls=int((grp == 0).sum()), n_genes=int(c83.shape[0]),
                  n_deg_published=776, n_deg_recomputed=int(len(deg83)),
                  n_deg_in_merged_gene_space=int(len(set(deg83) & set(genes)))),
    external=ext,
    assumptions=["probe-to-gene collapsing keeps the highest-mean probe per symbol (not stated in the paper)",
                 "the merged gene space is the intersection of the two platforms' symbols (count not stated)",
                 "GSE7158 is on a linear scale in GEO and was log2-transformed"],
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
