"""N0061: the GDC open-access STAR gene counts of TARGET-ALL-P2 -> the raw matrix that goes INTO the
normalisation, filter and batch correction, with the subtype labels and the year-of-diagnosis batch.

Nothing fitted happens here. The only sample-level decision is the paper's own replicate rule: "we identified
nine patient samples that had two replicates each. We thus retained only those with the highest total read
counts" (Methods 2.1).

Labels. The paper took the subtype from the `primary_diagnosis` column of the SummarizedExperiment; the GDC now
returns "Acute lymphocytic leukemia" for every one of these 378 cases, so the B/T split has to be rebuilt from
the open TARGET ALL clinical supplements: `Cell of Origin == "T Cell ALL"` in the Phase II Validation file
(245 cases, the paper's T-ALL count), `B-Precursor` in the Phase II Discovery file (103 cases), and the 30
remaining cases B-ALL by elimination (103 + 30 = 133, the paper's B-ALL count). `verify()` checks the result
against Table 1 of the paper, which cross-tabulates subtype by year of diagnosis for all eight years.
"""
import glob
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/N0061"), Path("/data/rba4/processed/N0061")
OUT.mkdir(parents=True, exist_ok=True)
GDC_CASES = RAW / "gdc_cases_TARGET-ALL-P2.tsv"
# Table 1 of the paper: year of diagnosis -> (number of B-ALL, number of T-ALL)
PAPER_TABLE1 = {2004: (10, 0), 2005: (39, 0), 2006: (33, 0), 2007: (20, 40),
                2008: (18, 29), 2009: (12, 81), 2010: (1, 73), 2011: (0, 22)}


def cell_of_origin():
    frames = []
    for f, sheet in [("Phase_II_Discovery", "Clinical Data"), ("Phase_II_Validation", "Clinical_Data")]:
        d = pd.read_excel(RAW / f"clinical/TARGET_ALL_ClinicalData_{f}_20230727.xlsx", sheet_name=sheet)
        d["usi"] = [str(u).split("-")[-1] for u in d["TARGET USI"]]
        frames.append(d[["usi", "Cell of Origin"]])
    return pd.concat(frames).drop_duplicates("usi").set_index("usi")["Cell of Origin"]


def build():
    files = sorted(glob.glob(str(RAW / "counts/*.rna_seq.augmented_star_gene_counts.tsv")))
    assert len(files) == 387, len(files)
    case = [os.path.basename(f).split("_")[0] for f in files]
    cols, totals = {}, {}
    index = None
    for f, c in zip(files, case):
        d = pd.read_csv(f, sep="\t", skiprows=1, usecols=["gene_id", "unstranded"])
        d = d[d["gene_id"].astype(str).str.startswith("ENSG")]
        g = d["gene_id"].str.replace(r"\.\d+$", "", regex=True).to_numpy()
        if index is None:
            index = g
        assert np.array_equal(index, g), f
        v = d["unstranded"].to_numpy(np.int64)
        if c not in totals or v.sum() > totals[c]:
            cols[c], totals[c] = v, int(v.sum())
    X = pd.DataFrame(cols, index=index)
    assert X.shape == (60660, 378), X.shape

    coo = cell_of_origin()
    short = pd.Series([c.split("-")[-1] for c in X.columns], index=X.columns)
    label = np.where(short.map(coo).eq("T Cell ALL"), "T-ALL", "B-ALL")
    gdc = pd.read_csv(GDC_CASES, sep="\t").set_index("submitter_id")
    year = gdc.loc[X.columns, "diagnoses.0.year_of_diagnosis"].to_numpy(int)
    s = pd.DataFrame(dict(case=X.columns, label=label, year=year, total_counts=[totals[c] for c in X.columns]))
    X.to_pickle(OUT / "raw_counts.pkl")
    s.to_csv(OUT / "samples.tsv", sep="\t", index=False)
    return X, s


def verify(s):
    ct = pd.crosstab(s["year"], s["label"])
    bad = {int(y): (int(ct.loc[y, "B-ALL"]), int(ct.loc[y, "T-ALL"])) for y in PAPER_TABLE1
           if (int(ct.loc[y, "B-ALL"]), int(ct.loc[y, "T-ALL"])) != PAPER_TABLE1[y]}
    print("year x subtype:\n", ct)
    print("matches Table 1 of the paper in every year:", not bad, bad or "")
    print("totals", s["label"].value_counts().to_dict(), "(paper: 133 B-ALL, 245 T-ALL)")
    assert not bad and s["label"].value_counts().to_dict() == {"T-ALL": 245, "B-ALL": 133}


if __name__ == "__main__":
    if not (OUT / "raw_counts.pkl").exists() or "--force" in sys.argv:
        X, s = build()
    else:
        X, s = pd.read_pickle(OUT / "raw_counts.pkl"), pd.read_csv(OUT / "samples.tsv", sep="\t")
    print("raw counts", X.shape)
    verify(s)
    gi = pd.read_csv(OUT / "geneInfoHT.tsv", sep="\t", index_col=0)
    print("geneInfoHT", gi.shape, "shared with the count matrix:", len(set(gi.index) & set(X.index)))
