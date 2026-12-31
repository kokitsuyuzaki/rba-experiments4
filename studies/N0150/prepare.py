"""N0150 (doi:10.3390/diagnostics12040821): the Kaggle "COVID-19 Symptoms and Presence" table -> matrix + labels.

The deposited file is `Covid Dataset.csv` (5,434 rows x 21 columns, every cell "Yes" or "No"). It is the input
*to* every fitted step of the paper, so nothing here is already filtered: the variance threshold, the Pearson
correlation screen and SMOTE are all reconstructed in `pipeline.py`.

Two column names in the deposit carry a trailing space ("Fatigue ", "Gastrointestinal "); they are stripped.
This script also checks the two quantities the paper prints from this table before any model is fitted, because
they are what identifies the file as the right one:

  * Figure 3 / Section 2.3: 5,434 samples, 4,383 COVID-19 positive and 1,051 negative (a 4.17:1 imbalance,
    the paper's "4:1");
  * Table 3: the Pearson correlation of each predictor with the COVID-19 column.

It additionally records something the paper does not: how many of the 5,434 rows are distinct. All twenty
predictors are binary, so the table can hold at most 2^18 = 262,144 distinct informative rows, and in fact
holds 466. That is a property of the data, not of the paper's order of operations, and it is reported
separately in notes.md (analysis_plan section 13: split defects of repeated records are recorded apart from
the preprocessing leak).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0150/unzipped/Covid Dataset.csv")
OUT = Path("/data/rba4/processed/N0150")
OUT.mkdir(parents=True, exist_ok=True)

# Table 3, "The correlation of predictors to COVID-19 attributes" (the paper's own figures)
TABLE3 = {
    "Sore throat": 0.503, "Dry Cough": 0.464, "Abroad travel": 0.444, "Breathing Problem": 0.444,
    "Attended Large Gathering": 0.390, "Contact with COVID Patient": 0.357, "Fever": 0.353,
    "Family working in Public Exposed Places": 0.160, "Visited Public Exposed Places": 0.112,
    "Hyper Tension": 0.103, "Asthma": 0.090, "Diabetes": 0.041, "Heart Disease": 0.027,
    "Gastrointestinal": -0.003, "Running Nose": -0.006, "Headache": -0.028, "Fatigue": -0.044,
    "Chronic Lung Disease": -0.057,
}

# Section 2.2, the sixteen predictors the paper carries into the model, in its own order
PUBLISHED_FEATURES = [
    "Sore throat", "Dry Cough", "Abroad travel", "Breathing Problem", "Attended Large Gathering",
    "Contact with COVID Patient", "Fever", "Family working in Public Exposed Places",
    "Visited Public Exposed Places", "Hyper Tension", "Asthma", "Diabetes", "Heart Disease",
    "Running Nose", "Headache", "Fatigue",
]

d = pd.read_csv(RAW)
d.columns = [c.strip() for c in d.columns]
assert d.shape == (5434, 21), d.shape
assert set(np.unique(d.values)) == {"Yes", "No"}, np.unique(d.values)

B = (d == "Yes").astype(np.int8)
y = B["COVID-19"].to_numpy(int)
X = B.drop(columns=["COVID-19"])
assert y.sum() == 4383 and (y == 0).sum() == 1051, (y.sum(), (y == 0).sum())

# --- the paper's Table 3, recomputed -------------------------------------------------------------
with np.errstate(invalid="ignore"):
    r = {c: float(np.corrcoef(X[c].to_numpy(float), y)[0, 1]) for c in X.columns}
agree = {c: dict(published=TABLE3[c], recomputed=round(r[c], 3)) for c in TABLE3}
n_match = sum(1 for c in TABLE3 if abs(round(r[c], 3) - TABLE3[c]) <= 0.0005)

# --- the paper's variance threshold --------------------------------------------------------------
# "We used 80% as the threshold" is scikit-learn's documented recipe VarianceThreshold(.8 * (1 - .8)) = 0.16.
var = X.var(ddof=0)
dropped = sorted(var[var <= 0.16].index)

X.to_pickle(OUT / "symptoms.pkl")
pd.DataFrame(dict(sample=np.arange(len(y)), y=y)).to_csv(OUT / "labels.tsv", sep="\t", index=False)

info = dict(
    n_samples=int(len(y)), n_features=int(X.shape[1]),
    class_counts=dict(positive=int(y.sum()), negative=int((y == 0).sum())),
    imbalance_ratio=round(float(y.sum() / (y == 0).sum()), 3),
    variance_at_80pc_threshold=dict(threshold=0.16, dropped=dropped, n_left=int(X.shape[1] - len(dropped)),
                                    published_n_left=18),
    table3=dict(n_predictors=len(TABLE3), n_matching_to_3dp=n_match, values=agree),
    published_feature_set=PUBLISHED_FEATURES,
    duplicate_rows=dict(n_rows=int(len(d)), n_distinct_rows=int(len(d.drop_duplicates())),
                        n_distinct_predictor_patterns=int(len(X.drop_duplicates())),
                        max_possible_patterns=int(2 ** (X.shape[1] - len(dropped)))),
    assumptions=[
        "the 80% variance threshold is read as scikit-learn's VarianceThreshold(.8*(1-.8)) = 0.16, which "
        "removes exactly the two constant columns and leaves the 18 features the paper reports",
        "trailing spaces in the column names 'Fatigue ' and 'Gastrointestinal ' are stripped",
    ],
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
