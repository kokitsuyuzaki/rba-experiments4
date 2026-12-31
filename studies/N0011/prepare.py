"""N0011 (doi:10.1016/j.heliyon.2024.e40772): Table S1 (mmc1.xlsx) -> samples x proteins matrix plus condition labels.

The supplementary sheet is the combined proteomics matrix *before* any feature selection, which is what the audit
needs. Rows are proteins (Ensembl_ID, Uniprot_ID, 53 intensity columns, Category); the condition of a sample is the
part of its column name before the final dash, exactly as the released script does
(`Code3_basic_ML.py`, step 4: `column.rsplit('-', 1)[0]`).

The released feature-selection step drops duplicate Uniprot_IDs before fitting, so the matrix written here is the
de-duplicated one (7145 -> 7124 proteins); the published count of 7145 proteins is checked before that drop.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0011"); OUT = Path("/data/rba4/processed/N0011"); OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(RAW / "mmc1.xlsx", sheet_name=0)
assert list(df.columns[:2]) == ["Ensembl_ID", "Uniprot_ID"] and df.columns[-1] == "Category"
assert df.shape[0] == 7145, df.shape            # "a total of 7145 proteins (features) were compiled"

# released code: index by Ensembl_ID, then drop duplicate Uniprot_IDs keeping the first
df = df.set_index("Ensembl_ID")
n_dup = int(df.Uniprot_ID.duplicated().sum())
df = df.drop_duplicates(subset=["Uniprot_ID"], keep="first")

X = df.drop(columns=["Uniprot_ID", "Category"])                 # proteins x samples
cond = np.array([c.rsplit("-", 1)[0] for c in X.columns])        # 12 experimental conditions
Z = pd.DataFrame(X.T.values, index=X.columns, columns=X.index)   # samples x proteins

classes, counts = np.unique(cond, return_counts=True)
assert len(classes) == 12, classes                               # "12 conditions (labels)"
assert counts.min() == 3                                         # K=3 = "the lowest number of replicates"

Z.to_pickle(OUT / "intensity.pkl")
pd.Series(cond, index=Z.index, name="condition").to_csv(OUT / "labels.tsv", sep="\t")
pd.Series(df.Category.values, index=df.index, name="category").to_csv(OUT / "category.tsv", sep="\t")

info = dict(n_proteins_published=7145, n_proteins_after_uniprot_dedup=int(Z.shape[1]), n_duplicate_uniprot=n_dup,
            n_samples=int(Z.shape[0]), n_conditions=int(len(classes)),
            replicates={c: int(n) for c, n in zip(classes, counts)},
            category_counts={k: int(v) for k, v in df.Category.value_counts().items()},
            value_min=float(np.nanmin(Z.values)), value_max=float(np.nanmax(Z.values)),
            zero_fraction=float((Z.values == 0).mean()))
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
