"""N0280 — build the pooled TCGA-PAAD + GSE57495 matrix, the survival labels and the KEGG metabolic gene sets.

The paper pools "transcriptomic and clinical data for 177 PAAD samples ... from the TCGA-PAAD cohort via the
UCSC Xena platform" with "the GSE57495 dataset, containing survival information for 63 PAAD samples" into
"a pooled data set of 17 247 genes with 240 samples (hereafter referred to as the pooled cohort)".

What this script writes to /data/rba4/processed/N0280/ is the matrix that goes *into* the first fitted step,
i.e. before the batch correction, before GSVA, before any selection:

  X.npy        240 x G, log2-scale expression, genes in common between the two platforms
  genes.npy    G gene symbols
  y.npy        240 x 2, (OS time in days, event)
  batch.npy    240 integer codes, 0 = TCGA-PAAD, 1 = GSE57495
  ids.npy      240 sample identifiers
  sets.json    {pathway name: [gene symbols present in `genes`]} for the KEGG metabolism pathways
  report.json  the counts, for the record

Per-sample steps only: the Xena matrix is already log2(count+1) and the GEO matrix is already log2 RMA, so
nothing here is fitted across samples.  Quantile-free: no cross-sample normalisation is applied, because that
is one of the steps under audit and must happen inside `pipeline.py` where it can be moved in and out of the
folds.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0280")
OUT = Path("/data/rba4/processed/N0280")


def tcga(units="tpm"):
    """Xena GDC TCGA-PAAD STAR expression with Ensembl ids -> gene symbols, primary tumours only.

    `units="tpm"` reads TCGA-PAAD.star_tpm.tsv.gz, log2(TPM+0.001) as Xena stores it; `units="counts"`
    reads the log2(count+1) STAR counts.  The paper says only "transcriptomic and clinical data ... were
    retrieved from the TCGA-PAAD cohort via the UCSC Xena platform" and never names the unit, so this is
    an assumption recorded in meta.yaml.  TPM is the unit that is comparable with a log2 microarray matrix.
    """
    f = "TCGA-PAAD.star_tpm.tsv.gz" if units == "tpm" else "TCGA-PAAD.star_counts.tsv.gz"
    df = pd.read_csv(RAW / f, sep="\t", index_col=0)
    pm = pd.read_csv(RAW / "gencode.v36.annotation.gtf.gene.probemap", sep="\t", index_col=0)
    sym = pm["gene"].reindex(df.index)
    df = df[sym.notna().values]
    df.index = sym.dropna().values
    df = df.groupby(level=0).max()                      # one row per symbol, the most expressed transcript set
    keep = [c for c in df.columns if c.endswith("-01A")]  # primary solid tumour
    df = df[keep]

    sv = pd.read_csv(RAW / "TCGA-PAAD.survival.tsv.gz", sep="\t", index_col=0)
    sv = sv.loc[[c for c in df.columns if c in sv.index]]
    sv = sv[np.isfinite(sv["OS.time"]) & np.isfinite(sv["OS"]) & (sv["OS.time"] > 0)]
    df = df[sv.index]
    return df, np.c_[sv["OS.time"].to_numpy(float), sv["OS"].to_numpy(float)]


def gse57495():
    """GSE57495 series matrix (log2, GPL15048) with probe ids -> GeneSymbol, plus OS months and vital status."""
    path = RAW / "GSE57495_series_matrix.txt.gz"
    chars, start = [], None
    with gzip.open(path, "rt") as fh:
        for i, line in enumerate(fh):
            if line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            if line.startswith("!series_matrix_table_begin"):
                start = i + 1
                break
    months = next(r for r in chars if r[0].startswith("overall survival"))
    status = next(r for r in chars if r[0].startswith("vital.status"))
    t = np.array([float(x.split(":", 1)[1]) for x in months]) * 30.4375   # months -> days, as Xena stores days
    e = np.array([1.0 if x.split(":", 1)[1].strip() == "DEAD" else 0.0 for x in status])

    df = pd.read_csv(path, sep="\t", skiprows=start, index_col=0, comment="!")
    df = df[[c for c in df.columns if c in set(gsm)]]
    df = df[gsm]

    # GPL15048 platform table: ID -> GeneSymbol
    txt = (RAW / "GPL15048_platform.txt").read_text(errors="replace").splitlines()
    b = txt.index("!platform_table_begin") + 1
    end = txt.index("!platform_table_end") if "!platform_table_end" in txt else len(txt)
    hdr = txt[b].split("\t")
    ic, sc = hdr.index("ID"), hdr.index("GeneSymbol")
    m = {}
    for line in txt[b + 1:end]:
        f = line.split("\t")
        if len(f) > sc and f[sc].strip():
            m[f[ic]] = f[sc].strip()
    sym = pd.Series(df.index.map(m), index=df.index)
    df = df[sym.notna().values]
    df.index = sym.dropna().values
    df = df.groupby(level=0).max()
    ok = np.isfinite(t) & (t > 0)
    return df.loc[:, df.columns[ok]], np.c_[t[ok], e[ok]]


def kegg_sets(genes):
    """KEGG human pathways of the Metabolism class whose name contains 'metabolism', as gene-symbol sets.

    The paper says only that it took "41 metabolism-related pathways" from "the KEGG database in the MsigDB
    repository" and never lists them, so the exact 41 cannot be recovered.  The rule applied here is stated
    in meta.yaml as an assumption: hsa00xxx (KEGG's Metabolism class) whose KEGG name contains "metabolism".
    The four pathways the paper names by KEGG id -- ko00480, ko00270, ko00500, ko00592 -- are all included.
    """
    names = {}
    for line in (RAW / "kegg_pathway_list_hsa.txt").read_text().splitlines():
        pid, nm = line.split("\t")
        names[pid] = nm.replace(" - Homo sapiens (human)", "")
    want = {p for p, nm in names.items()
            if p.startswith("hsa00") and len(p) == 8 and "metabolism" in nm.lower()}

    sym = {}
    for line in (RAW / "kegg_gene_list_hsa.txt").read_text().splitlines():
        f = line.split("\t")
        if len(f) >= 4 and f[3]:
            sym[f[0]] = f[3].split(";")[0].split(",")[0].strip()

    sets = {}
    for line in (RAW / "kegg_pathway_gene_links.txt").read_text().splitlines():
        p, g = line.split("\t")
        p = p.replace("path:", "")
        if p in want:
            s = sym.get(g)
            if s:
                sets.setdefault(p, set()).add(s)

    present = set(genes)
    out = {f"{p} {names[p]}": sorted(present & v) for p, v in sets.items()}
    return {k: v for k, v in sorted(out.items()) if len(v) >= 10}


def main(units="tpm"):
    OUT.mkdir(parents=True, exist_ok=True)
    A, ya = tcga(units)
    B, yb = gse57495()
    common = sorted(set(A.index) & set(B.index))
    A, B = A.loc[common], B.loc[common]

    X = np.c_[A.to_numpy(float), B.to_numpy(float)].T          # samples x genes
    y = np.r_[ya, yb]
    batch = np.r_[np.zeros(A.shape[1], int), np.ones(B.shape[1], int)]
    ids = np.r_[A.columns.to_numpy(), B.columns.to_numpy()]
    genes = np.array(common)

    keep = np.isfinite(X).all(0) & (X.std(0) > 0)
    X, genes = X[:, keep], genes[keep]

    sets = kegg_sets(genes)
    np.save(OUT / "X.npy", X.astype(np.float32))
    np.save(OUT / "genes.npy", genes)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "batch.npy", batch)
    np.save(OUT / "ids.npy", ids)
    (OUT / "sets.json").write_text(json.dumps(sets, indent=1))

    rep = dict(
        tcga_units=units,
        n_tcga=int(A.shape[1]), n_gse57495=int(B.shape[1]), n_samples=int(X.shape[0]),
        paper_n_tcga=177, paper_n_gse57495=63, paper_n_pooled=240,
        n_genes=int(X.shape[1]), paper_n_genes=17247,
        n_events=int(y[:, 1].sum()), n_pathways=len(sets), paper_n_pathways=41,
        median_os_days=float(np.median(y[:, 0])),
        named_pathways_present={k: any(k in s for s in sets)
                                for k in ["hsa00480", "hsa00270", "hsa00500", "hsa00592", "hsa00430",
                                          "hsa00230", "hsa00240"]},
    )
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "tpm")
