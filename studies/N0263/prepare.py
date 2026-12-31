"""N0263 - build the cohort matrices for the glioma immune-related signature (IRS).

Writes /data/rba4/processed/N0263/:
    X.npy        samples x genes, z-scored within cohort, common gene symbols
    genes.txt    gene symbols, one per line (column order of X)
    samples.tsv  sample id, cohort, OS.time, OS, tcga_batch
    pool.txt     the surrogate immune-subtype DEG pool (see notes.md)
    prepare_check.json

Sample membership and the survival labels are taken from the paper's own Supplementary Table 1
(12575_2025_308_MOESM1_ESM.xlsx, "The list of survival info of the five cohorts"), so the cohorts
are the authors' cohorts and the outcome is the authors' outcome.  CGGA_693 and CGGA_325 appear in
that table but their expression matrices could not be retrieved (www.cgga.org.cn returned HTTP 503
on 2026-12-31 for the site root and for the download endpoint), so only TCGA, GSE16011 and GSE43378
are built here.

Run: cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0263/prepare.py
"""
from __future__ import annotations
import gzip, json, re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0263")
OUT = Path("/data/rba4/processed/N0263")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- labels

def authors_table() -> pd.DataFrame:
    """Supplementary Table 1: the authors' own sample list, cohort and overall survival."""
    d = pd.read_excel(RAW / "12575_2025_308_MOESM1_ESM.xlsx", skiprows=2)
    d.columns = ["ID", "cohort", "OS.time", "OS"]
    d = d.dropna(subset=["ID"]).copy()
    d["OS.time"] = d["OS.time"].astype(float)
    d["OS"] = d["OS"].astype(int)
    return d


# ---------------------------------------------------------------- TCGA

def ensembl_to_symbol() -> dict:
    pm = pd.read_csv(RAW / "gencode.v36.gene.probemap", sep="\t")
    return dict(zip(pm["id"], pm["gene"]))


def _read_xena(path: Path) -> pd.DataFrame:
    """Xena star_tpm / star_counts: rows Ensembl_ID, columns TCGA barcodes, values log2(x+eps)."""
    d = pd.read_csv(path, sep="\t", index_col=0)
    d.columns = [c[:-1] if re.fullmatch(r"TCGA(-[^-]+){2}-\d{2}[A-Z]", c) else c for c in d.columns]
    return d


def tcga_unit() -> str:
    """star_tpm for both projects or star_counts for both - never a mixture of the two units."""
    both_tpm = all((RAW / f"TCGA-{p}.star_tpm.tsv.gz").exists() for p in ("GBM", "LGG"))
    return "star_tpm" if both_tpm else "star_counts"


def _counts_to_logcpm(d: pd.DataFrame) -> pd.DataFrame:
    """log2(CPM+1) from Xena's log2(count+1).  A FALLBACK ONLY - not equivalent to TPM.

    The paper used TPM.  CPM is not a substitute for it: TPM divides by the length-weighted total
    sum(c/L) while CPM divides by sum(c), and that denominator ratio varies from sample to sample,
    so the two differ by a per-sample factor as well as a per-gene one.  Per-gene z-scoring removes
    the per-gene part and not the per-sample part.  Measured on TCGA-GBM, where both Xena files
    could be retrieved, the per-gene z-scores of log2(CPM) and log2(TPM) agree at a median
    correlation of 0.986 (mean absolute z difference 0.115), i.e. close but not the same matrix.
    This path is therefore used only if star_tpm could not be downloaded, and prepare_check.json
    flags it so that the fidelity note in meta.yaml stays truthful.
    """
    lin = np.power(2.0, d.values) - 1.0
    lin = np.clip(lin, 0, None)
    lib = lin.sum(axis=0, keepdims=True)
    cpm = lin / np.where(lib > 0, lib, 1) * 1e6
    return pd.DataFrame(np.log2(cpm + 1.0), index=d.index, columns=d.columns)


def load_tcga(ids: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    """TPM for the authors' TCGA samples, symbol-collapsed, with the GBM/LGG batch label."""
    unit = tcga_unit()
    frames, batch = [], {}
    for project in ("GBM", "LGG"):
        d = _read_xena(RAW / f"TCGA-{project}.{unit}.tsv.gz")
        if unit == "star_counts":
            d = _counts_to_logcpm(d)
        d = d.loc[:, [c for c in d.columns if c in ids]]
        # several patients were sequenced from more than one vial (…-01A and …-01B), which collapse
        # to the same barcode once the vial letter is stripped; keep one column per barcode
        d = d.loc[:, ~d.columns.duplicated()]
        for c in d.columns:
            batch[c] = project
        frames.append(d)
    X = pd.concat(frames, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    sym = ensembl_to_symbol()
    X.index = [sym.get(i, i) for i in X.index]
    X = X[[not str(i).startswith("ENSG") for i in X.index]]
    # a symbol carried by several Ensembl ids: keep the most highly expressed row, as is usual
    X = X.groupby(level=0).max()
    return X, pd.Series(batch)


# ---------------------------------------------------------------- GEO

def _series_matrix(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as f:
        lines = f.read().split("\n")
    a = lines.index("!series_matrix_table_begin") + 1
    b = next(i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_end"))
    body = [l.split("\t") for l in lines[a:b] if l.strip()]
    hdr = [c.strip('"') for c in body[0]]
    d = pd.DataFrame(body[1:], columns=hdr).set_index(hdr[0])
    d.index = [i.strip('"') for i in d.index]
    return d.apply(pd.to_numeric, errors="coerce")


def gpl570_symbol() -> tuple[dict, dict]:
    """GPL570 annotation -> {probe: symbol} and {entrez: symbol}."""
    probe, entrez = {}, {}
    with open(RAW / "GPL570_annotation.txt", errors="replace") as f:
        for line in f:
            if line.startswith("ID\tGB_ACC"):
                cols = line.rstrip("\n").split("\t")
                iS, iE = cols.index("Gene Symbol"), cols.index("ENTREZ_GENE_ID")
                break
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(iS, iE):
                continue
            s = p[iS].split(" /// ")[0].strip()
            if not s:
                continue
            probe[p[0]] = s
            for e in p[iE].split(" /// "):
                e = e.strip()
                if e.isdigit():
                    entrez.setdefault(e, s)
    return probe, entrez


def load_geo(acc: str, ids: set[str], probe_map: dict) -> pd.DataFrame:
    d = _series_matrix(RAW / f"{acc}_series_matrix.txt.gz")
    d = d.loc[:, [c for c in d.columns if c in ids]]
    d.index = [probe_map.get(str(i), None) for i in d.index]
    d = d[[i is not None for i in d.index]]
    return d.groupby(level=0).max()


# ---------------------------------------------------------------- immune subtype pool

def gmt(path: Path) -> dict:
    out = {}
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) > 2:
            out[p[0]] = set(p[2:])
    return out


def ssgsea(X: np.ndarray, genes: list[str], sets: dict, alpha: float = 0.25) -> pd.DataFrame:
    """Barbie (2009) single-sample GSEA enrichment score, rank-weighted running sum."""
    idx = {g: i for i, g in enumerate(genes)}
    order = np.argsort(np.argsort(X, axis=1), axis=1) + 1          # within-sample ranks
    out = {}
    for name, members in sets.items():
        cols = np.array(sorted(idx[g] for g in members if g in idx))
        if len(cols) < 10:
            continue
        es = np.empty(len(X))
        for s in range(len(X)):
            r = order[s]
            o = np.argsort(-r)                                      # genes by decreasing rank
            hit = np.isin(o, cols)
            w = np.where(hit, r[o].astype(float) ** alpha, 0.0)
            p_hit = np.cumsum(w) / max(w.sum(), 1e-12)
            p_mis = np.cumsum(~hit) / max((~hit).sum(), 1)
            es[s] = (p_hit - p_mis).sum()
        out[name] = es
    return pd.DataFrame(out)


def consensus_cluster(Z: np.ndarray, k: int, reps: int = 1000, frac: float = 0.8, seed: int = 0):
    """Consensus clustering by repeated subsampling + k-means; returns labels and the PAC score."""
    from sklearn.cluster import KMeans
    n = len(Z)
    rng = np.random.default_rng(seed)
    co = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for r in range(reps):
        take = rng.choice(n, int(frac * n), replace=False)
        lab = KMeans(k, n_init=4, random_state=r).fit_predict(Z[take])
        same = lab[:, None] == lab[None, :]
        co[np.ix_(take, take)] += same
        cnt[np.ix_(take, take)] += 1
    C = np.divide(co, cnt, out=np.zeros_like(co), where=cnt > 0)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    D = 1 - C
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), k, criterion="maxclust")
    off = C[np.triu_indices(n, 1)]
    pac = float(((off > 0.1) & (off < 0.9)).mean())
    return lab, pac


# ---------------------------------------------------------------- main

def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from rba4.steps import ComBat, limma_p, bh

    tab = authors_table()
    check = {"authors_table_rows": int(len(tab)),
             "authors_cohort_sizes": tab.cohort.value_counts().to_dict()}

    tcga_ids = set(tab[tab.cohort == "TCGA"].ID)
    Xt, batch = load_tcga(tcga_ids)
    check["tcga_samples_matched"] = int(Xt.shape[1])
    check["tcga_source"] = tcga_unit()
    check["tcga_batch_counts"] = batch.value_counts().to_dict()

    probe_map, entrez_map = gpl570_symbol()
    g16 = load_geo("GSE16011", set(tab[tab.cohort == "GSE16011"].ID),
                   {f"{e}_at": s for e, s in entrez_map.items()})
    g43 = load_geo("GSE43378", set(tab[tab.cohort == "GSE43378"].ID), probe_map)
    check["GSE16011_samples_matched"] = int(g16.shape[1])
    check["GSE43378_samples_matched"] = int(g43.shape[1])

    genes = sorted(set(Xt.index) & set(g16.index) & set(g43.index))
    check["n_common_genes"] = len(genes)

    # --- ComBat across the GBM/LGG batch, as the paper's "combat function from the sva R package"
    T = Xt.loc[genes].T                                     # samples x genes
    code = (batch.loc[T.index] == "LGG").astype(float).values
    cb = ComBat(n_cov=0).fit(np.column_stack([code, T.values]))
    Tc = cb.transform(np.column_stack([code, T.values]))
    check["combat_applied"] = True

    Tcorr = pd.DataFrame(Tc, index=T.index, columns=genes)   # ComBat-corrected, still log2 expression
    blocks, meta = [], []
    for name, M in (("TCGA", Tcorr), ("GSE16011", g16.loc[genes].T), ("GSE43378", g43.loc[genes].T)):
        V = M.values.astype(float)
        V = (V - V.mean(0)) / np.where(V.std(0) > 0, V.std(0), 1)   # z-score within cohort
        blocks.append(V)
        for s in M.index:
            meta.append((s, name))
    X = np.vstack(blocks)
    assert int((pd.DataFrame(meta, columns=["s", "c"]).c == "TCGA").sum()) == 692, "TCGA must be 692"
    samples = pd.DataFrame(meta, columns=["sample", "cohort"])
    samples = samples.merge(tab[["ID", "OS.time", "OS"]], left_on="sample", right_on="ID", how="left").drop(columns="ID")
    samples["tcga_batch"] = [batch.get(s, "") for s in samples["sample"]]
    assert samples["OS.time"].notna().all(), "a sample is missing the authors' survival label"
    check["X_shape"] = list(X.shape)
    check["cohort_sizes_built"] = samples.cohort.value_counts().to_dict()

    # --- surrogate immune-subtype gene pool (see notes.md: the paper's CIBERSORT/
    #     ConsensusClusterPlus chain cannot be reproduced; this stands in for it and is
    #     held identical in every condition)
    tc = samples.cohort == "TCGA"
    Xtc = X[tc.values]
    hall = gmt(RAW / "h.all.v2023.2.Hs.symbols.gmt")
    immune = {k: v for k, v in hall.items() if any(
        t in k for t in ("INFLAMMATORY_RESPONSE", "INTERFERON_GAMMA_RESPONSE", "INTERFERON_ALPHA_RESPONSE",
                         "IL6_JAK_STAT3_SIGNALING", "IL2_STAT5_SIGNALING", "COMPLEMENT",
                         "ALLOGRAFT_REJECTION", "TNFA_SIGNALING_VIA_NFKB"))}
    S = ssgsea(Xtc, genes, immune)
    Zs = ((S - S.mean()) / S.std()).values
    lab, pac = consensus_cluster(Zs, 3, reps=200, seed=0)
    check["immune_sets_used"] = sorted(S.columns)
    check["subtype_sizes"] = {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))}
    check["pac_k3"] = pac

    # DEGs between the subtypes, on the ComBat-corrected log2 expression (NOT on the z-scores: a
    # fold change has to be read on the expression scale).  The pool is the intersection of the
    # three pairwise comparisons, which is the Venn in the paper's Fig. 2D.
    #
    # The paper states no threshold for this comparison, only the resulting count, 259.  The
    # conventional FDR < 0.05 with |log2FC| > 1 gives 68 genes here, and on a pool that small the
    # univariate Cox screen that follows keeps every gene, which would leave one of the two audited
    # steps unmeasurable.  The fold-change cut is therefore set to the value whose common-DEG count
    # comes closest to the 259 the paper reports.  That matches a design parameter the paper states
    # and not any performance value: the cut is fixed here, before any condition is run, and the
    # whole count curve is recorded below so the choice is inspectable.
    E = Tcorr.values.astype(float)
    pv, lfc = {}, {}
    for a, b in ((1, 2), (1, 3), (2, 3)):
        sel = np.isin(lab, [a, b])
        pv[(a, b)] = bh(limma_p(E[sel], (lab[sel] == b).astype(int)))
        lfc[(a, b)] = E[lab == b].mean(0) - E[lab == a].mean(0)

    def common(cut):
        return np.logical_and.reduce([(pv[k] < 0.05) & (np.abs(lfc[k]) > cut) for k in pv])

    cuts = [round(c, 2) for c in np.arange(0.3, 1.45, 0.05)]
    curve = {c: int(common(c).sum()) for c in cuts}
    cut = min(cuts, key=lambda c: abs(curve[c] - 259))
    pool_mask = common(cut)
    pool = [g for g, m in zip(genes, pool_mask) if m]
    check["deg_cut_curve"] = curve
    check["deg_cut_chosen"] = cut
    check["pairwise_deg_counts"] = {f"C{a}_vs_C{b}": int(((pv[(a, b)] < 0.05) &
                                                          (np.abs(lfc[(a, b)]) > cut)).sum())
                                    for a, b in pv}
    check["n_pool_common_degs"] = len(pool)
    check["paper_n_common_degs"] = 259
    check["deg_threshold"] = (f"FDR<0.05 and |log2FC|>{cut}; the paper states no threshold for this "
                              "step, only that the comparison yielded 259 common DEGs")

    np.save(OUT / "X.npy", X.astype(np.float32))
    np.save(OUT / "tcga_corrected.npy", E.astype(np.float32))   # ComBat-corrected log2 expression
    np.save(OUT / "subtype.npy", lab.astype(np.int16))          # surrogate immune subtypes
    (OUT / "genes.txt").write_text("\n".join(genes) + "\n")
    (OUT / "pool.txt").write_text("\n".join(pool) + "\n")
    samples.to_csv(OUT / "samples.tsv", sep="\t", index=False)

    # the paper's own eight-gene signature, for the A0 reproduction check
    sig = pd.read_excel(RAW / "12575_2025_308_MOESM2_ESM.xlsx", skiprows=2)
    sig.columns = ["gene", "cox_coef", "superpc_importance"]
    sig = sig.dropna(subset=["gene"])
    sig.to_csv(OUT / "published_signature.tsv", sep="\t", index=False)
    check["published_signature_genes"] = list(sig.gene)
    check["published_signature_present_in_matrix"] = [g for g in sig.gene if g in set(genes)]

    (Path(__file__).parent / "prepare_check.json").write_text(json.dumps(check, indent=1, default=str))
    print(json.dumps(check, indent=1, default=str))


if __name__ == "__main__":
    main()
