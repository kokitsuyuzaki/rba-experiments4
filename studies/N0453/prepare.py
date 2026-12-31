"""N0453 (doi:10.1155/2019/7294582): the two breast-cancer datasets of Experiment I, exactly as they enter
the clustering.

Wbcd is the UCI Breast Cancer Wisconsin (Diagnostic) set: 569 rows, an identifier, the M/B diagnosis and 30
real features. Bcwo is the UCI Breast Cancer Wisconsin (Original) set: 699 rows, an identifier, 9 integer
features and the class (2 = benign, 4 = malignant); the paper's 683 rows are what remains after the sixteen
records with a missing attribute are dropped, which is what the paper says it does ("if the instances
contained in the datasets have the missing values in different attributes, they will be discarded").

The positive class is cancer, by Section 3.2: "the noncancer class is given 'negative' and the cancer is given
'positive.'" No scaling, filtering or feature selection is applied, because the paper describes none and the
matrix that goes into the K-means clustering is the raw feature matrix.

Writes /data/rba4/processed/N0453/{wbcd.tsv, bcwo.tsv}: `label` (1 = cancer) and the features.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0453")
OUT = Path("/data/rba4/processed/N0453")


def read_member(zpath, member):
    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as f:
            return pd.read_csv(f, header=None, dtype=str)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    d = read_member(RAW / "breast_cancer_wisconsin_diagnostic.zip", "wdbc.data")
    assert d.shape == (569, 32), d.shape
    w = pd.DataFrame(d.iloc[:, 2:].to_numpy(float), columns=[f"f{i}" for i in range(30)])
    w.insert(0, "label", (d.iloc[:, 1].to_numpy() == "M").astype(int))
    w.insert(0, "id", d.iloc[:, 0].to_numpy())
    print("Wbcd", w.shape, "cancer", int(w.label.sum()), "noncancer", int((1 - w.label).sum()),
          "ratio %.4f" % ((1 - w.label).sum() / w.label.sum()), "(paper: 569 samples, 30 features, ratio 1.8)")

    b = read_member(RAW / "breast_cancer_wisconsin_original.zip", "breast-cancer-wisconsin.data")
    assert b.shape == (699, 11), b.shape
    keep = ~(b == "?").any(axis=1)
    print("Bcwo: dropped", int((~keep).sum()), "records with a missing attribute")
    b = b[keep]
    o = pd.DataFrame(b.iloc[:, 1:10].to_numpy(float), columns=[f"f{i}" for i in range(9)])
    o.insert(0, "label", (b.iloc[:, 10].to_numpy() == "4").astype(int))
    o.insert(0, "id", b.iloc[:, 0].to_numpy())
    print("Bcwo", o.shape, "cancer", int(o.label.sum()), "noncancer", int((1 - o.label).sum()),
          "ratio %.4f" % ((1 - o.label).sum() / o.label.sum()),
          "(paper: 683 samples, 9 features, ratio 1.8577)")
    assert len(o) == 683, len(o)

    w.to_csv(OUT / "wbcd.tsv", sep="\t", index=False)
    o.to_csv(OUT / "bcwo.tsv", sep="\t", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
