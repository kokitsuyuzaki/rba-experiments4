"""N0068: the authors' own CSVs -> the 918 real patients (matrix + labels) plus the two augmented tables.

The 918-row file is the matrix that goes *into* the resampling step, which is what the audit needs.
The two augmented files are kept only to reproduce the authors' own evaluation (condition A0); their
synthetic rows are never evaluated in conditions A and B.
"""
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0068")
OUT = Path("/data/rba4/processed/N0068"); OUT.mkdir(parents=True, exist_ok=True)

real = pd.read_csv(RAW / "combined_statslogExcluded.csv")
smote = pd.read_csv(RAW / "combined_statslogExcluded_SMOTE.csv")
ctgan = pd.read_csv(RAW / "combined_statslogExcluded_SMOTE_GenderBalancedWithCTGAN.csv")

# ---- the paper's Table 1 and Figure 3 ----
assert real.shape == (918, 12), real.shape
assert dict(real.target.value_counts()) == {1: 508, 0: 410}, real.target.value_counts().to_dict()
assert smote.shape == (1016, 12) and dict(smote.target.value_counts()) == {1: 508, 0: 508}
assert ctgan.shape == (1542, 12)
assert real.isna().sum().sum() == 0
print("real 918 x 12, target 508/410 | SMOTE 1016 at 508/508 | SMOTE+CTGAN 1542")
print("SMOTE+CTGAN sex x target:\n", pd.crosstab(ctgan.sex, ctgan.target))

# ---- do the 918 real rows survive unchanged inside the SMOTE file? ----
key = lambda d: set(map(tuple, d.values.tolist()))
kept = len(key(real) & key(smote))
print(f"rows of the real file also present in the SMOTE file: {kept} of {len(key(real))} distinct")

FEATURES = [c for c in real.columns if c != "target"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]   # the notebook uses a regressor for these
real.to_pickle(OUT / "real.pkl")
smote.to_pickle(OUT / "smote.pkl")
ctgan.to_pickle(OUT / "ctgan.pkl")
pd.Series(FEATURES).to_csv(OUT / "features.csv", index=False, header=False)
print("features:", FEATURES)
print("continuous:", CONTINUOUS)
print("wrote", OUT)
