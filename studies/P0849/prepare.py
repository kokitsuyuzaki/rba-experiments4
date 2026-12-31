"""P0849 (doi:10.1038/s41598-025-26583-z): the three public diabetes tables the paper names in its reference list.

The three source datasets are written out *before* the steps that the paper fitted on all samples
(zero/NaN replacement by a column mean, SMOTE-ENN), so that those steps can be moved inside a fold.
Steps that use nothing from other samples (category encoding, the paper's fixed fills: Pregnancies -> 0,
Pdiabetes/gender/smoking_history -> "Unknown") are applied here.

Outputs under /data/rba4/processed/P0849/:
  pima.npz            768 x 8   X (zeros kept where the paper calls them missing), y, feature names, impute_cols
  diab2019.npz        950 x p   X, y   (two rows with an unusable target removed, as the paper describes)
  dpd.npz           100000 x p  X, y
"""
import io, re, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/P0849"), Path("/data/rba4/processed/P0849")
OUT.mkdir(parents=True, exist_ok=True)


def pima():
    a = pd.read_csv(RAW / "pima_diabetes.csv")
    b = pd.read_csv(RAW / "pima_uci_crosscheck.csv", header=None)
    b.columns = a.columns
    assert a.equals(b.astype(a.dtypes.to_dict())), "the two PIMA mirrors differ"
    assert a.shape == (768, 9) and a.Outcome.sum() == 268, a.shape        # Table 2: 768 records, 268 positive
    y = a.pop("Outcome").values.astype(int)
    cols = list(a.columns)
    # "physiologically implausible zero values representing missing measurements in five clinical features"
    imp = [cols.index(c) for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]]
    np.savez(OUT / "pima.npz", X=a.values.astype(float), y=y, cols=np.array(cols), impute_cols=np.array(imp))
    return a.shape, y.sum()


def arff(path):
    txt = Path(path).read_text(errors="replace")
    names, rows = [], []
    for line in txt.splitlines():
        s = line.strip()
        if s.upper().startswith("@ATTRIBUTE"):
            names.append(s.split()[1])
        elif s.upper().startswith("@DATA"):
            rows = txt.split(s, 1)[1]
            break
    d = pd.read_csv(io.StringIO(rows), header=None, skipinitialspace=True, quotechar="'")
    d.columns = names
    return d


def diab2019():
    d = arff(RAW / "Diabetes-Dataset-2019.arff")
    assert d.shape == (952, 18), d.shape
    d = d.rename(columns={"Pregancies": "Pregnancies", "UriationFreq": "UrinationFreq"})   # the paper's own corrections
    t = d.pop("Diabetic").astype(str).str.strip()                 # "whitespace variations (e.g. ' no' vs 'no')"
    keep = t.isin(["yes", "no"])
    d, t = d[keep.values], t[keep.values]
    y = (t == "yes").astype(int).values
    d["Pregnancies"] = d["Pregnancies"].fillna(0)                 # "Pregnancies with zero (assuming non-pregnant status)"
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype(str).str.strip().replace({"nan": "Unknown"})
    num = [c for c in d.columns if d[c].dtype != object]
    cat = [c for c in d.columns if d[c].dtype == object]
    E = pd.get_dummies(d[cat], drop_first=True).astype(float)     # "one-hot encoding (drop_first=True)"
    X = pd.concat([d[num].astype(float).reset_index(drop=True), E.reset_index(drop=True)], axis=1)
    imp = [list(X.columns).index("BMI")]                          # "BMI was imputed with column mean"
    np.savez(OUT / "diab2019.npz", X=X.values, y=y, cols=np.array(list(X.columns)), impute_cols=np.array(imp))
    return X.shape, int(y.sum())


def dpd():
    d = pd.read_csv(RAW / "diabetes_prediction_dataset.csv")
    assert d.shape == (100000, 9) and d.diabetes.sum() == 8500, d.shape   # Table 2: 100,000 records, 8,500 positive
    y = d.pop("diabetes").values.astype(int)
    for c in ["gender", "smoking_history"]:
        d[c] = d[c].fillna("Unknown")                             # "filled with 'Unknown' to explicitly represent missingness"
    num = [c for c in d.columns if d[c].dtype != object]
    cat = [c for c in d.columns if d[c].dtype == object]
    E = pd.get_dummies(d[cat], drop_first=True).astype(float)
    X = pd.concat([d[num].astype(float), E], axis=1)
    imp = [list(X.columns).index(c) for c in ["bmi", "HbA1c_level", "blood_glucose_level", "age"]]
    np.savez(OUT / "dpd.npz", X=X.values, y=y, cols=np.array(list(X.columns)), impute_cols=np.array(imp))
    return X.shape, int(y.sum())


if __name__ == "__main__":
    print("pima    ", pima())
    print("diab2019", diab2019())
    print("dpd     ", dpd())
