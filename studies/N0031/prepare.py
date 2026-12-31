"""N0031: the Kaggle "survey lung cancer" table -> 309 x 15 predictor matrix and the LUNG_CANCER label.

Column order and coding follow Table 1 of the paper: GENDER is M/F, every other survey item is coded 2 (true)
or 1 (false), AGE is numeric, and LUNG_CANCER is YES/NO. The paper's Table 2 gives the mean and standard
deviation of each attribute on the 309-row dataset, which this script checks against the parsed table.
"""
import zipfile
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0031")
OUT = Path("/data/rba4/processed/N0031"); OUT.mkdir(parents=True, exist_ok=True)
EXT = RAW / "extract"

if not (EXT / "survey lung cancer.csv").exists():
    EXT.mkdir(exist_ok=True)
    with zipfile.ZipFile(RAW / "lung-cancer-kaggle.zip") as z: z.extractall(EXT)

d = pd.read_csv(EXT / "survey lung cancer.csv")
d.columns = [c.strip() for c in d.columns]
assert d.shape == (309, 16), d.shape

y = d.pop("LUNG_CANCER").str.strip().map({"YES": 1, "NO": 0}).to_numpy()
assert set(np.unique(y)) == {0, 1}
n1, n0 = int((y == 1).sum()), int((y == 0).sum())
assert (n1, n0) == (270, 39), (n1, n0)            # paper: 309 instances, 39 non-cancer cases

d["GENDER"] = d["GENDER"].str.strip().map({"M": 1, "F": 0})   # Table 2 gives GD mean 0.52, i.e. M = 1
X = d.astype(float)
assert list(X.columns) == ["GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
                           "CHRONIC DISEASE", "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL CONSUMING",
                           "COUGHING", "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN"], list(X.columns)

# Table 2 of the paper, "Total data count 309" block (mean, std of each attribute, then LC)
PAPER = {"GENDER": (0.52, 0.50), "AGE": (62.65, 8.21), "SMOKING": (1.56, 0.49), "YELLOW_FINGERS": (1.56, 0.49),
         "ANXIETY": (1.49, 0.50), "PEER_PRESSURE": (1.50, 0.50), "CHRONIC DISEASE": (1.50, 0.50),
         "FATIGUE": (1.67, 0.47), "ALLERGY": (1.55, 0.49), "WHEEZING": (1.55, 0.49),
         "ALCOHOL CONSUMING": (1.55, 0.49), "COUGHING": (1.57, 0.49), "SHORTNESS OF BREATH": (1.63, 0.48),
         "SWALLOWING DIFFICULTY": (1.46, 0.49), "CHEST PAIN": (1.55, 0.49)}
bad = []
for c, (m, s) in PAPER.items():
    gm, gs = float(X[c].mean()), float(X[c].std(ddof=0))
    if abs(gm - m) > 0.015 or abs(gs - s) > 0.015: bad.append((c, round(gm, 3), m, round(gs, 3), s))
print("attributes disagreeing with Table 2 (col, got_mean, paper_mean, got_sd, paper_sd):", bad)
print("LC mean: got %.3f paper 0.87" % y.mean())

np.save(OUT / "X.npy", X.to_numpy(float)); np.save(OUT / "y.npy", y)
(OUT / "columns.txt").write_text("\n".join(X.columns))
print("written", OUT, X.shape, "positives", n1, "negatives", n0)
