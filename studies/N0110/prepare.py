"""N0110 (10.3389/fbinf.2026.1794098) -- assemble the merged training cohort and the two
external cohorts for the male tumour versus male non-tumour task.

Sources, all open and already fetched (see downloads.tsv):
  TCGA-BLCA      431 augmented_star_gene_counts.tsv files from the GDC, addressed by the
                 authors' own tumor_sample_sheet.tsv / control_sample_sheet.tsv; sex from
                 clinical.tsv.  412 tumours + 19 normals, exactly Table 1.
  GTEx v10       gene_reads_bladder.gct, 59,033 genes x 77 samples; sex from the subject
                 phenotype file (SEX 1 = male).  48 male + 29 female, exactly Table 1.
  GSE133624      reads-count-all-sample.txt, with the authors' sex and tissue keys.  65.
  GSE236932      mRNA_countmatrix.csv, which holds TPM-scale values (column sums ~8e5), 63
                 samples of which the paper uses 58.
  GSE188715      the TPM table shipped in the authors' repository, 70 samples, gene symbols.

TPM: the GDC files carry `tpm_unstranded` directly.  For the count-only cohorts (GTEx,
GSE133624) the per-gene effective length is recovered from the GDC files themselves, since
TPM_g = (c_g / L_g) / sum(c/L) * 1e6 implies c_g / TPM_g = L_g * constant within a sample; the
median ratio over 20 GDC samples gives L_g up to one global factor, which TPM normalisation
cancels.  This keeps the length table inside the deposited data instead of importing an
annotation the paper does not name beyond "the GRCh38.p13 reference genome".

Genes are keyed on the Ensembl id without its version; GSE188715 carries symbols only and is
mapped through the GDC files' own gene_name column.

Writes /data/rba4/processed/N0110/: per-cohort log2(TPM+1) matrices *before* any z-scoring,
which is the input to the step under test, plus the metadata tables.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0110")
REPO = RAW / "repo"
OUT = Path("/data/rba4/processed/N0110")


def read_gdc():
    sheets = pd.concat([pd.read_csv(REPO / f, sep="\t") for f in
                        ("tumor_sample_sheet.tsv", "control_sample_sheet.tsv")])
    clin = pd.read_csv(REPO / "clinical.tsv", sep="\t", low_memory=False)
    sex = (clin[["cases.submitter_id", "demographic.gender"]].drop_duplicates()
           .set_index("cases.submitter_id")["demographic.gender"].to_dict())
    files = {p.name: p for p in RAW.glob("tcga_blca/*/*.tsv")}
    cols, meta, lengths = [], [], []
    index = None
    for _, r in sheets.iterrows():
        p = files.get(r["File Name"])
        if p is None:
            continue
        d = pd.read_csv(p, sep="\t", skiprows=1,
                        usecols=["gene_id", "gene_name", "unstranded", "tpm_unstranded"])
        d = d[d.gene_id.astype(str).str.startswith("ENSG")]
        gid = d.gene_id.str.split(".").str[0].to_numpy()
        if index is None:
            index = gid
            names = d.gene_name.to_numpy()
        assert np.array_equal(gid, index)
        cols.append(d.tpm_unstranded.to_numpy(float))
        if len(lengths) < 20:
            c, t = d.unstranded.to_numpy(float), d.tpm_unstranded.to_numpy(float)
            lengths.append(np.where(t > 0, c / np.maximum(t, 1e-12), np.nan))
        meta.append(dict(sample=r["Sample ID"], case=r["Case ID"],
                         tumour=int(r["Tissue Type"] == "Tumor"),
                         sex=str(sex.get(r["Case ID"], "")).lower()))
    L = np.nanmedian(np.vstack(lengths), 0)
    return pd.DataFrame(meta), np.vstack(cols), index, names, L


def counts_to_tpm(C, L):
    r = C / np.where(np.isfinite(L) & (L > 0), L, np.nan)
    s = np.nansum(r, 1, keepdims=True)
    return np.nan_to_num(r / np.where(s > 0, s, 1) * 1e6)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gmeta, Gtpm, ens, names, L = read_gdc()
    sym2ens = {}
    for s, e in zip(names, ens):
        sym2ens.setdefault(str(s), e)
    rep = {"TCGA": dict(n=int(len(gmeta)),
                        by=gmeta.groupby(["sex", "tumour"]).size().to_dict().__str__())}

    # GTEx
    gct = pd.read_csv(REPO / "gene_reads_bladder.gct", sep="\t", skiprows=2)
    gid = gct.Name.astype(str).str.split(".").str[0].to_numpy()
    gsub = pd.read_csv(REPO / "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt", sep="\t")
    sexmap = dict(zip(gsub.SUBJID, gsub.SEX))
    gcols = [c for c in gct.columns if c.startswith("GTEX-")]
    subj = ["-".join(c.split("-")[:2]) for c in gcols]
    Xg = gct[gcols].to_numpy(float).T
    tmeta = pd.DataFrame(dict(sample=gcols, case=subj, tumour=0,
                              sex=["male" if sexmap.get(s) == 1 else "female" for s in subj]))
    rep["GTEx"] = {"n": len(gcols), "male": int((tmeta.sex == "male").sum())}

    # GSE133624
    g6 = pd.read_csv(RAW / "GSE133624_reads-count-all-sample.txt.gz", sep="\t", index_col=0)
    key = pd.read_csv(REPO / "GSE133624_sample_key.txt", sep="\t")
    gk = pd.read_csv(REPO / "GSE133624_gender_key.txt", sep="\t")
    col = key.Tissue_ID.str.replace("-T$", "", regex=True)
    k = pd.DataFrame(dict(column=col, gsm=key.Sample_ID)).merge(
        gk.rename(columns={"Sample_ID": "gsm", "Gender": "sex"}), on="gsm")
    k = k[k.column.isin(g6.columns)]
    X6 = g6[k.column.tolist()].to_numpy(float).T
    m6 = pd.DataFrame(dict(sample=k.gsm, case=k.column,
                           tumour=(k.column.str[0] == "T").astype(int),
                           sex=k.sex.str.lower()))
    rep["GSE133624"] = {"n": int(len(m6)),
                        "by": m6.groupby(["sex", "tumour"]).size().to_dict().__str__()}

    # external cohorts
    rows = [r for r in csv.reader(open(REPO / "GSE236932_sample_key.txt"), delimiter="\t")]
    hdr = [h for h in rows[0] if h.strip()]
    k2 = pd.DataFrame([r[: len(hdr)] for r in rows[1:]], columns=hdr)
    e2 = pd.read_csv(RAW / "GSE236932_mRNA_countmatrix.csv.gz", index_col=1)
    e2cols = [c for c in e2.columns if c != "genename"]
    k2 = k2[k2.Sample.isin(e2cols)]
    X2 = e2[k2.Sample.tolist()].apply(pd.to_numeric, errors="coerce").to_numpy(float).T
    m2 = pd.DataFrame(dict(sample=k2["GEO ID"], case=k2.Sample,
                           tumour=(k2.Category.str.strip() == "Tumor").astype(int),
                           sex=k2.Gender.str.strip().str.lower()))
    e2ens = e2.index.astype(str).str.split(".").str[0].to_numpy()
    rep["GSE236932"] = {"n_key": len(rows) - 1, "n_matched": int(len(m2)),
                        "by": m2.groupby(["sex", "tumour"]).size().to_dict().__str__()}

    k3 = pd.read_csv(REPO / "GSE188715_key.txt", sep="\t")
    e3 = pd.read_csv(REPO / "GSE188715_tpm.txt", sep="\t", index_col=0)
    k3 = k3[k3.Sample_ID.isin(e3.columns)]
    X3 = e3[k3.Sample_ID.tolist()].to_numpy(float).T
    m3 = pd.DataFrame(dict(sample=k3.GEO_ID, case=k3.Sample_ID,
                           tumour=(k3.Category.str.strip() == "Tumor").astype(int),
                           sex=k3.Gender.str.strip().str.lower()))
    e3ens = np.array([sym2ens.get(str(s), "") for s in e3.index])
    rep["GSE188715"] = {"n": int(len(m3)), "mapped_genes": int((e3ens != "").sum()),
                        "by": m3.groupby(["sex", "tumour"]).size().to_dict().__str__()}

    # TPM for the cohorts that deposit counts only; the GDC files already ship TPM
    Lg = pd.Series(L, index=ens).groupby(level=0).median()
    T_gtex = counts_to_tpm(Xg, Lg.reindex(gid).to_numpy())
    T_g6 = counts_to_tpm(X6, Lg.reindex(
        g6.index.astype(str).str.split(".").str[0]).to_numpy())

    cohorts = {
        "TCGA": (Gtpm, ens, gmeta),
        "GTEx": (T_gtex, gid, tmeta),
        "GSE133624": (T_g6, g6.index.astype(str).str.split(".").str[0].to_numpy(), m6),
        "GSE236932": (X2, e2ens, m2),
        "GSE188715": (X3, e3ens, m3),
    }
    shared = None
    for k_, (_, idx, _) in cohorts.items():
        s = {g for g in idx if g.startswith("ENSG")}
        shared = s if shared is None else (shared & s)
    shared = np.array(sorted(shared))
    rep["n_shared_genes"] = int(len(shared))

    for name, (M, idx, mt) in cohorts.items():
        d = pd.DataFrame(M.T, index=idx).groupby(level=0).sum()   # duplicate ids summed
        V = np.log2(d.reindex(shared).to_numpy(float).T + 1.0)
        np.save(OUT / f"{name}_X.npy", np.nan_to_num(V))
        mt.assign(dataset=name).to_csv(OUT / f"{name}_meta.tsv", sep="\t", index=False)
    (OUT / "genes.txt").write_text("\n".join(shared) + "\n")
    print(json.dumps(rep, indent=2))
    (OUT / "prepare_summary.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
