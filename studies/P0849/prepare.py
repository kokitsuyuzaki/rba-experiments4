"""P0849 (doi:10.1038/s41598-025-26583-z): the three public diabetes tables the paper cites as its data.

Reference list of the paper (back matter, "Data availability: The data sets provided during the current study
are available in [40,41,42]"):
  38  UCI Machine Learning Repository, PIMA Indians Diabetes Database, kaggle.com/datasets/uciml/pima-indians-diabetes-database
  39  Diabetes Prediction Dataset, kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
  40  Diabetes Dataset (2019), kaggle.com/datasets/tigganeha4/diabetes-dataset-2019
Kaggle needs an account, so each table is taken from a mirror whose contents are checked against the
record counts and class counts the paper prints in its Table 2 (see downloads.tsv and meta.yaml).

The three tables are written out *before* the steps the paper fitted on all samples (replacement of a missing
value by a column mean, SMOTE-ENN), so that those steps can be moved inside a fold. Missing entries are left
as NaN. Steps that use nothing from other samples are applied here: category encoding and the paper's fixed
fills (Pregnancies -> 0, Pdiabetes/gender/smoking_history -> "Unknown").

Outputs under /data/rba4/processed/P0849/: pima.npz, diab2019.npz, dpd.npz, each with X, y, cols, impute_cols.
"""
import io
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/P0849"), Path("/data/rba4/processed/P0849")
OUT.mkdir(parents=True, exist_ok=True)
# "The Age field in Diabetes 2019, expressed in ranges (e.g. '40-44', '70 or older'), is converted into
# numerical values by averaging or extracting the lower boundary" -- lower boundary taken here; any monotone
# encoding gives the same tree ensembles, which are the models this study evaluates.
AGE = {"less than 40": 0.0, "40-49": 40.0, "50-59": 50.0, "60 or older": 60.0}


def save(name, X: pd.DataFrame, y, imp):
    np.savez(OUT / name, X=X.values.astype(float), y=np.asarray(y, int),
             cols=np.array(list(X.columns)), impute_cols=np.array(sorted(imp), dtype=int))
    return X.shape, int(np.sum(y)), [list(X.columns)[i] for i in sorted(imp)]


def pima():
    a = pd.read_csv(RAW / "pima_diabetes.csv")
    b = pd.read_csv(RAW / "pima_uci_crosscheck.csv", header=None)
    b.columns = a.columns
    assert a.equals(b.astype(a.dtypes.to_dict())), "the two PIMA mirrors differ"
    assert a.shape == (768, 9) and a.Outcome.sum() == 268, a.shape        # Table 2: 768 records, 268 positive
    y = a.pop("Outcome").values
    # "physiologically implausible zero values representing missing measurements in five clinical features:
    #  Glucose, BloodPressure, SkinThickness, Insulin, and BMI. These values were replaced with respective
    #  column means" -- marked NaN here, filled by the fittable ColMean stage
    imp = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for c in imp:
        a.loc[a[c] == 0, c] = np.nan
    return save("pima.npz", a, y, [list(a.columns).index(c) for c in imp])


def arff(path):
    txt = Path(path).read_text(errors="replace")
    names = []
    for line in txt.splitlines():
        s = line.strip()
        if s.upper().startswith("@ATTRIBUTE"):
            names.append(s.split()[1])
        elif s.upper().startswith("@DATA"):
            d = pd.read_csv(io.StringIO(txt.split(s, 1)[1]), header=None, skipinitialspace=True,
                            quotechar="'", na_values=["?"])
            d.columns = names
            return d
    raise ValueError("no @DATA")


def diab2019():
    d = arff(RAW / "Diabetes-Dataset-2019.arff")
    assert d.shape == (952, 18), d.shape
    d = d.rename(columns={"Pregancies": "Pregnancies", "UriationFreq": "UrinationFreq"})  # the paper's own corrections
    t = d.pop("Diabetic")
    keep = t.notna().values                                        # one row has no usable target
    d, t = d[keep].reset_index(drop=True), t[keep]
    y = (t.astype(str).str.strip() == "yes").astype(int).values
    d["Age"] = d["Age"].astype(str).str.strip().map(AGE)
    d["BPLevel"] = d["BPLevel"].astype(str).str.strip().str.lower()
    d["Pregnancies"] = d["Pregnancies"].fillna(0.0)                # "Pregnancies with zero (assuming non-pregnant status)"
    d["Pdiabetes"] = d["Pdiabetes"].astype(str).str.strip().replace({"nan": "Unknown"})   # "Pdiabetes with 'Unknown'"
    num = [c for c in d.columns if d[c].dtype != object]
    cat = [c for c in d.columns if d[c].dtype == object]
    E = pd.get_dummies(d[cat], drop_first=True).astype(float)      # "one-hot encoding (drop_first=True)"
    X = pd.concat([d[num].astype(float), E], axis=1)
    assert X["BMI"].isna().sum() > 0 and X.drop(columns=["BMI"]).isna().sum().sum() == 0
    return save("diab2019.npz", X, y, [list(X.columns).index("BMI")])  # "BMI was imputed with column mean"


def dpd():
    d = pd.read_csv(RAW / "diabetes_prediction_dataset.csv")
    assert d.shape == (100000, 9) and d.diabetes.sum() == 8500, d.shape   # Table 2: 100,000 records, 8,500 positive
    y = d.pop("diabetes").values
    for c in ["gender", "smoking_history"]:
        d[c] = d[c].fillna("Unknown")                              # "filled with 'Unknown' to represent missingness"
    num = [c for c in d.columns if d[c].dtype != object]
    cat = [c for c in d.columns if d[c].dtype == object]
    E = pd.get_dummies(d[cat], drop_first=True).astype(float)
    X = pd.concat([d[num].astype(float), E], axis=1)
    assert X.isna().sum().sum() == 0, "this table has no missing value, so no column-mean step applies"
    return save("dpd.npz", X, y, [])


if __name__ == "__main__":
    for f in (pima, diab2019, dpd):
        print(f.__name__.ljust(9), f())
