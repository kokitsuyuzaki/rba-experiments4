"""N0229 (doi:10.1016/j.celrep.2018.03.046) -> the Ras classifier's X, y and covariates.

Rebuilds data/pancan_rnaseq_freeze.tsv.gz, data/pancan_mutation_freeze.tsv.gz and
data/copy_number_gain_status.tsv.gz of greenelab/pancancer from the PanCanAtlas files, following
scripts/initialize/process_sample_freeze.py and scripts/initialize/process_copynumber.py exactly.
The two large inputs match the md5sums the repository ships:
  mc3.v0.2.8.PUBLIC.maf.gz      639ad8f8386e98dacc22e439188aa8fa
  pancan_GISTIC_threshold.tsv   6d983890c5693a556621142eead3d3bb
The expression matrix is the GDC PanCanAtlas EBPlusPlusAdjustPANCAN RNASeqV2 table, which is the
figshare mirror the repository downloads as data/raw/pancan_normalized_rnaseq.tsv.

Outputs in /data/rba4/processed/N0229/:
  expr_freeze.npy / expr_genes.txt / expr_samples.txt   9,075-sample x 20,529-gene float32 matrix
  model.pkl                                             the 16-cancer-type, hypermutator-filtered
                                                        modelling set: y, DISEASE, log10_mut
"""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0229")
SRC = Path("/data/rba4/src/N0229/x/pancancer-master")
OUT = Path("/data/rba4/processed/N0229"); OUT.mkdir(parents=True, exist_ok=True)

GENES = ["KRAS", "HRAS", "NRAS"]              # ras_analysis.sh --genes 'KRAS,HRAS,NRAS'
DISEASES = ["BLCA", "CESC", "COAD", "ESCA", "HNSC", "LUAD", "LUSC", "OV", "PAAD", "PCPG",
            "READ", "SKCM", "STAD", "TGCT", "THCA", "UCEC"]
MUTATIONS = {"Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
             "Missense_Mutation", "Nonsense_Mutation", "Nonstop_Mutation", "RNA",
             "Splice_Site", "Translation_Start_Site"}


def expression():
    if (OUT / "expr_freeze.npy").exists():
        X = np.load(OUT / "expr_freeze.npy", mmap_mode="r")
        return X, (OUT / "expr_genes.txt").read_text().split(), (OUT / "expr_samples.txt").read_text().split()
    freeze = pd.read_csv(SRC / "data/sample_freeze.tsv", sep="\t", index_col=0)
    path = RAW / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"
    head = pd.read_csv(path, sep="\t", nrows=0)
    df = pd.read_csv(path, sep="\t", index_col=0,
                     dtype={c: np.float32 for c in head.columns[1:]})
    df.index = [i.split("|")[0] for i in df.index]
    df.columns = [c[:15] for c in df.columns]
    df = df.drop("?").fillna(0).sort_index(axis=1)
    df = df.drop("SLC35E2")                                   # listed twice; both dropped
    df = df.T
    keep = sorted(set(freeze.SAMPLE_BARCODE) & set(df.index))
    df = df.loc[keep]
    df = df[~df.index.duplicated()]
    np.save(OUT / "expr_freeze.npy", df.to_numpy(np.float32))
    (OUT / "expr_genes.txt").write_text("\n".join(df.columns))
    (OUT / "expr_samples.txt").write_text("\n".join(df.index))
    return df.to_numpy(np.float32), list(df.columns), list(df.index)


def mutation_status(samples):
    cols = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"]
    m = pd.read_csv(RAW / "mc3.v0.2.8.PUBLIC.maf.gz", sep="\t", usecols=cols, low_memory=False)
    m = m[m.Variant_Classification.isin(MUTATIONS)]
    m["SAMPLE_BARCODE"] = m.Tumor_Sample_Barcode.str[:15]
    mut = pd.DataFrame(0, index=samples, columns=GENES, dtype=int)
    for g in GENES:
        hit = set(m.loc[m.Hugo_Symbol == g, "SAMPLE_BARCODE"])
        mut[g] = [int(s in hit) for s in samples]
    return mut


def copy_gain(samples):
    c = pd.read_csv(RAW / "pancan_GISTIC_threshold.tsv", sep="\t", index_col=0,
                    usecols=lambda n: True)
    c = c.drop(columns=["Locus ID", "Cytoband"])
    c.columns = [x[:15] for x in c.columns]
    c = c.loc[GENES].T
    c = c.reindex(samples).fillna(0).astype(int)
    return (c == 2).astype(int)                                # only "deep gain" counts


def main():
    X, genes, samples = expression()
    freeze = pd.read_csv(SRC / "data/sample_freeze.tsv", sep="\t", index_col=0).set_index("SAMPLE_BARCODE")
    burden = pd.read_csv(SRC / "data/mutation_burden_freeze.tsv", sep="\t", index_col=0)

    mut = mutation_status(samples)
    gain = copy_gain(samples)
    y = pd.concat([mut, gain.add_suffix("_gain")], axis=1)
    y["total_status"] = y.max(axis=1)
    y["DISEASE"] = freeze.DISEASE.reindex(samples).to_numpy()

    cnt = y.groupby("DISEASE").total_status.sum()
    prop = cnt / y.DISEASE.value_counts().sort_index()
    auto = sorted(cnt.index[(cnt > 15) & (prop > 0.05)])

    # remove_hyper, verbatim from pancancer_classifier.py: log10_mut < 5 * sd(log10_mut)
    keep_burden = burden.index[burden.log10_mut < 5 * burden.log10_mut.std()]
    sel = [s for s in samples if y.DISEASE[s] in DISEASES and s in set(keep_burden)]

    pos = {s: i for i, s in enumerate(samples)}
    idx = np.array([pos[s] for s in sel])
    model = pd.DataFrame(dict(y=y.total_status.loc[sel].to_numpy(),
                              disease=y.DISEASE.loc[sel].to_numpy(),
                              log10_mut=burden.log10_mut.reindex(sel).to_numpy(),
                              row=idx), index=sel)
    model.to_pickle(OUT / "model.pkl")

    # the text says the MAD filter ran on all 9,075 tumours, the released code on the modelled subset
    from statsmodels.robust.scale import mad
    def top(rows):
        d = mad(np.asarray(X[rows], np.float64))
        return set(np.asarray(genes)[np.argsort(-d, kind="stable")[:8000]])
    t_all, t_mod = top(np.arange(len(samples))), top(idx)
    jac = len(t_all & t_mod) / len(t_all | t_mod)

    rep = dict(n_freeze_samples=len(samples), n_genes=len(genes),
               n_ras_events_freeze=int(y.total_status.sum()),
               diseases_auto_filter=auto, diseases_used=DISEASES,
               n_model=len(sel), n_model_positive=int(model.y.sum()),
               n_model_negative=int((model.y == 0).sum()),
               n_hypermutators_removed=int(len(samples) - len(set(keep_burden) & set(samples))),
               mad8000_jaccard_all9075_vs_model=round(jac, 4),
               published_train_test=[4283, 476], published_train_wt_mut=[3374, 909],
               authors_summary=dict(testing_auroc=0.8411712278494285,
                                    cv_auroc=0.8433298575856399,
                                    n_features=8034, alpha=0.1, l1_ratio=0.15,
                                    source="classifiers/RAS/classifier_summary.txt"))
    for k, v in rep.items():
        print(f"{k}: {v}")
    (OUT / "prepare_report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
