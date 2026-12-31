"""N0209 (doi:10.1016/j.isci.2023.108042): rebuild the merged SLE-vs-control cohort of 943 samples.

Table S2A of the paper (mmc3.xlsx, sheet A) fixes how many SLE and control samples each series contributes:

    GSE110174 144/10   GSE39088 20/46   GSE61635 64/30   GSE45291 292/20   GSE185047 87/10
    GSE29536 batch 1 16/11   GSE29536 batch 2 80/14   GSE22098 28/17   GSE72326 34/20    total 765/178

The table gives counts, not sample identifiers.  The rules below reproduce eight of the nine batches exactly
from fields deposited in GEO; only the GSE72326 SLE group falls two samples short (32 instead of 34) under the
paper's stated rule of excluding nephritis patients.  The per-batch comparison is printed and is recorded in
meta.yaml; nothing is padded to reach 943.

Per-dataset processing follows the paper's description (quantile normalisation within each series, genes with
IQR 0 dropped, one probe per gene symbol chosen by the largest IQR, merge on the shared symbols).  The paper
started from CEL/IDAT level data (RMA, neqc); this script starts from the GEO series matrices, which is
recorded as the F3 assumption.

Writes /data/rba4/processed/N0209/{merged.pkl, samples.tsv}.
"""
import gzip, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0209")
OUT = Path("/data/rba4/processed/N0209"); OUT.mkdir(parents=True, exist_ok=True)

# batch -> (series, platform, published SLE count, published CTL count)
BATCHES = [
    ("GSE110174", "GSE110174", "GPL13158", 144, 10),
    ("GSE39088", "GSE39088", "GPL570", 20, 46),
    ("GSE61635", "GSE61635", "GPL570", 64, 30),
    ("GSE45291", "GSE45291", "GPL13158", 292, 20),
    ("GSE185047", "GSE185047", "GPL570", 87, 10),
    ("GSE29536_b1", "GSE29536", "GPL6102", 16, 11),
    ("GSE29536_b2", "GSE29536", "GPL6102", 80, 14),
    ("GSE22098", "GSE22098", "GPL6947", 28, 17),
    ("GSE72326", "GSE72326", "GPL10558", 34, 20),
]


def meta(path):
    rows = {}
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
    return pd.DataFrame(out, index=ids)


def pick(batch, M):
    """Return a Series over sample ids with 1 = SLE, 0 = control, restricted to the paper's selection."""
    g = lambda c: M[c] if c in M.columns else pd.Series([""] * len(M), index=M.index)
    t = M.get("Sample_title_0", pd.Series([""] * len(M), index=M.index))
    d = M.get("Sample_description_0", pd.Series([""] * len(M), index=M.index))
    if batch == "GSE110174":
        return pd.Series(np.where(g("ch_group") == "SLE", 1, np.where(g("ch_group") == "control", 0, -1)), index=M.index)
    if batch == "GSE39088":
        # the 20 SLE arrays of the placebo arm; the 46 untreated healthy individuals (in-vitro stimulated
        # healthy arrays are not controls)
        sle = (g("ch_disease state") == "SLE") & (g("ch_treatment") == "placebo")
        ctl = d.str.contains("healthy individual, no treatment", na=False)
        return pd.Series(np.where(sle, 1, np.where(ctl, 0, -1)), index=M.index)
    if batch == "GSE61635":
        sle = g("ch_diagnosis").str.contains("lupus", case=False, na=False) & t.str.contains(r"V1\s*$", regex=True)
        ctl = g("ch_diagnosis").str.contains("healthy", case=False, na=False)
        return pd.Series(np.where(sle, 1, np.where(ctl, 0, -1)), index=M.index)
    if batch == "GSE45291":
        return pd.Series(np.where(g("ch_disease").str.startswith("SLE"), 1,
                                  np.where(g("ch_disease") == "Control", 0, -1)), index=M.index)
    if batch == "GSE185047":
        sle = (g("ch_diagnosis") == "SLE") & (g("ch_treatment") == "PBO") & \
              (g("ch_time point") == "Dose 1 on Week 0")
        ctl = g("ch_diagnosis") == "Healthy"
        return pd.Series(np.where(sle, 1, np.where(ctl, 0, -1)), index=M.index)
    if batch.startswith("GSE29536"):
        tag = "(27)" if batch.endswith("b1") else "(94)"
        ds = g("ch_gxbdataset_biirinternal")
        inb = ds.str.contains("P2 LUPUS - ALR " + tag, regex=False, na=False)
        st = g("ch_disease_status")
        return pd.Series(np.where(inb & (st == "SLE"), 1, np.where(inb & (st == "Healthy"), 0, -1)), index=M.index)
    if batch == "GSE22098":
        return pd.Series(np.where(g("ch_illness") == "ASLE", 1,
                                  np.where(g("ch_healthy control") == "ASLE", 0, -1)), index=M.index)
    if batch == "GSE72326":
        # the paper excludes nephritis patients where the information exists; GSE72326 records "ever renal"
        sle = (g("ch_group") == "SLE") & (g("ch_ever renal") == "N")
        ctl = g("ch_group") == "Healthy control of SLE"
        return pd.Series(np.where(sle, 1, np.where(ctl, 0, -1)), index=M.index)
    raise ValueError(batch)


def platform_map(gpl):
    out = {}
    with gzip.open(RAW / f"{gpl}.annot.gz", "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!platform_table_begin"):
                hdr = next(h).rstrip("\n").split("\t"); i, j = hdr.index("ID"), hdr.index("Gene symbol")
                for line in h:
                    if line.startswith("!platform_table_end"): break
                    f = line.rstrip("\n").split("\t")
                    if len(f) <= max(i, j): continue
                    s = f[j].strip()
                    if s and s != "---" and "///" not in s: out[f[i].strip()] = s
                break
    assert out, gpl
    return out


def expression(gse, ids):
    path = RAW / f"{gse}_series_matrix.txt.gz"
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!series_matrix_table_begin"):
                hdr = [x.strip().strip('"') for x in next(h).rstrip("\n").split("\t")]
                break
    X = pd.read_csv(path, sep="\t", comment="!", header=None, names=hdr, low_memory=False, on_bad_lines="skip")
    X = X[X[hdr[0]].notna() & ~X[hdr[0]].astype(str).str.startswith("!")]
    X = X.set_index(hdr[0]).apply(pd.to_numeric, errors="coerce")
    return X[[c for c in ids if c in X.columns]]


def quantile_normalise(X):
    """Columns are samples: map every column onto the mean of the sorted columns (RMA's step)."""
    V = X.values.astype(float)
    ok = ~np.isnan(V).any(1)
    W = V[ok]
    ref = np.sort(W, axis=0).mean(1)
    for j in range(W.shape[1]):
        r = W[:, j].argsort().argsort()
        W[:, j] = ref[r]
    V[ok] = W
    return pd.DataFrame(V, index=X.index, columns=X.columns)


def main():
    maps, frames, rows, report = {}, {}, [], []
    cache = {}
    for batch, gse, gpl, n_sle, n_ctl in BATCHES:
        if gse not in cache: cache[gse] = meta(RAW / f"{gse}_series_matrix.txt.gz")
        M = cache[gse]
        lab = pick(batch, M)
        sel = lab[lab >= 0]
        got = (int((sel == 1).sum()), int((sel == 0).sum()))
        report.append((batch, got[0], n_sle, got[1], n_ctl))
        print(f"{batch:12s} SLE {got[0]:4d} (paper {n_sle:4d})   CTL {got[1]:3d} (paper {n_ctl:3d})", flush=True)
        if gpl not in maps: maps[gpl] = platform_map(gpl)
        X = expression(gse, list(sel.index))
        X = X.loc[:, sel.index]
        if np.nanmax(X.values) > 100: X = np.log2(X.clip(lower=1))
        X = quantile_normalise(X)
        iqr = X.quantile(0.75, axis=1) - X.quantile(0.25, axis=1)
        sym = pd.Series(X.index.map(maps[gpl].get), index=X.index)
        keep = sym.notna() & (iqr > 0) & X.notna().all(1)
        X, sym, iqr = X[keep.values], sym[keep.values], iqr[keep.values]
        # one probe per gene symbol: the one with the largest IQR across samples
        order = iqr.sort_values(ascending=False).index
        best = sym.loc[order].drop_duplicates()
        X = X.loc[best.index]
        X.index = best.values
        frames[batch] = X.T
        for s in sel.index: rows.append((s, batch, gse, int(sel[s])))
    genes = sorted(set.intersection(*[set(f.columns) for f in frames.values()]))
    print("shared gene symbols:", len(genes), "(the paper reports 13,111)")
    Z = pd.concat([f[genes] for f in frames.values()])
    S = pd.DataFrame(rows, columns=["sample", "batch", "series", "label"]).set_index("sample").loc[Z.index]
    print("samples:", len(Z), "SLE:", int(S.label.sum()), "CTL:", int((S.label == 0).sum()), "(the paper: 943 = 765 + 178)")
    Z.to_pickle(OUT / "merged.pkl"); S.to_csv(OUT / "samples.tsv", sep="\t")
    pd.DataFrame(report, columns=["batch", "sle_rebuilt", "sle_published", "ctl_rebuilt", "ctl_published"]) \
        .to_csv(OUT / "cohort_check.tsv", sep="\t", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
