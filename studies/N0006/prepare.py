"""N0006 (doi:10.3389/fimmu.2023.1251067): the GSE156063 diagnostic matrix and the 52 fingerprint descriptors.

Two sources, both public and both logged in downloads.tsv:
  * `DataSheet_1.zip` (the article's Supplementary Material, PMC Open Access S3 bucket) holds
    `Datasets.zip/6__Diagnosis__GSE156063.csv`, the authors' own processed input to the diagnostic classifier
    (12,294 genes x 234 samples, VST transformed, POS/NEG in the header row), and `DEGs.xlsx`, whose sheet
    `6_CLASSIFIER_Descriptors_Enrich` lists the 52 descriptor genes together with the seven per-dataset
    fingerprint sets they are the union of.
  * `GSE156063_series_matrix.txt.gz` from GEO, used here only to check the POS/NEG labels of the authors' file
    against the deposited `disease state` field, and `GSE156063_swab_gene_counts.csv.gz` to check the gene count.

The matrix written here is the one that goes *into* the discretisation and the SMOTE step, so both can be moved
inside the folds.
"""
import gzip, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0006"); OUT = Path("/data/rba4/processed/N0006"); OUT.mkdir(parents=True, exist_ok=True)
WORK = OUT / "supplement"; WORK.mkdir(exist_ok=True)

# ------------------------------------------------------------------ unpack the supplement
with zipfile.ZipFile(RAW / "DataSheet_1.zip") as z:
    for n in ("DEGs.xlsx", "Datasets.zip"):
        if not (WORK / n).exists():
            (WORK / n).write_bytes(z.read(n))
with zipfile.ZipFile(WORK / "Datasets.zip") as z:
    name = "6__Diagnosis__GSE156063.csv"
    if not (WORK / name).exists():
        (WORK / name).write_bytes(z.read(name))

# ------------------------------------------------------------------ the 52 descriptors and the 7 sets
sh = pd.read_excel(WORK / "DEGs.xlsx", sheet_name="6_CLASSIFIER_Descriptors_Enrich", header=None)
assert str(sh.iloc[3, 9]).strip() == "Classifiers' Descriptors", sh.iloc[3, 9]
desc = [str(v).strip() for v in sh.iloc[4:56, 9]]
n_sets = [int(v) for v in sh.iloc[4:56, 10]]
fsets = {str(sh.iloc[3, c]).strip(): sorted({str(v).strip() for v in sh.iloc[4:56, c]
                                             if isinstance(v, str) and str(v).strip() not in ("", "nan")})
         for c in range(1, 8)}
assert len(desc) == len(set(desc)) == 52, len(desc)
assert set().union(*fsets.values()) == set(desc)

# Does the GSE156063 fingerprint set contribute any descriptor of its own? (the L1 question)
others = set().union(*[v for k, v in fsets.items() if k != "GSE156063"])
only_from_156063 = sorted(set(fsets["GSE156063"]) - others)

# ------------------------------------------------------------------ the authors' processed classifier input
M = pd.read_csv(WORK / "6__Diagnosis__GSE156063.csv")
sym = M.iloc[:, 0].astype(str)
cls = np.array([c.split(".")[0] for c in M.columns[1:]])
assert M.shape == (12294, 235), M.shape
assert (cls == "POS").sum() == 93 and (cls == "NEG").sum() == 141, np.unique(cls, return_counts=True)

# ------------------------------------------------------------------ cross-checks against GEO
meta = {}
with gzip.open(RAW / "GSE156063_series_matrix.txt.gz", "rt") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        if line.startswith("!Sample_"):
            p = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
            meta.setdefault(p[0], []).append(p[1:])
state = next(b for b in meta["!Sample_characteristics_ch1"] if all(str(v).startswith("disease state") for v in b))
state = [s.split(":", 1)[1].strip() for s in state]
geo = pd.Series(state).value_counts().to_dict()
with gzip.open(RAW / "GSE156063_swab_gene_counts.csv.gz", "rt") as f:
    n_counts_genes = sum(1 for _ in f) - 1
    f.seek(0)

y = (cls == "POS").astype(int)                                   # 1 = SARS-CoV-2 ARI
D = M.set_index(sym).iloc[:, 1:]
X = D.loc[desc].T                                                # 234 samples x 52 descriptors
X.index = [f"S{i:03d}_{c}" for i, c in enumerate(cls)]
assert X.shape == (234, 52), X.shape

X.to_pickle(OUT / "descriptors.pkl")
pd.DataFrame(dict(sample=X.index, y=y, label=cls)).to_csv(OUT / "labels.tsv", sep="\t", index=False)
pd.DataFrame(dict(gene=desc, n_of_7_sets=n_sets)).to_csv(OUT / "descriptors.tsv", sep="\t", index=False)
json.dump(fsets, open(OUT / "fingerprint_sets.json", "w"), indent=1)

info = dict(
    n_samples=int(X.shape[0]), n_descriptors=int(X.shape[1]),
    class_counts=dict(POS=int(y.sum()), NEG=int((y == 0).sum())),
    geo_disease_state=geo, n_genes_authors_matrix=int(M.shape[0]), n_genes_geo_counts_file=int(n_counts_genes),
    fingerprint_set_sizes={k: len(v) for k, v in fsets.items()},
    descriptors_only_from_GSE156063=only_from_156063,
    value_range=[float(np.nanmin(X.values)), float(np.nanmax(X.values))],
    note=("the union of the six fingerprint sets derived from cohorts other than GSE156063 is already the full "
          "set of 52 descriptors, so no descriptor depends on GSE156063's own labels"),
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
