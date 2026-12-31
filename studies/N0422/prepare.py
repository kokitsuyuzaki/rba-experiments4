"""N0422: build the 774 x 12 yeast fitness matrix from the OSF deposit of Schmidlin et al.

Input: /data/rba4/raw/N0422/Small_Fitness_Table_all12cond_9may23.csv, the long-format fitness table the
readme of OSF pxyv9 names for the published figures. One row per (barcode, condition); the paper states that
"Fitness measurements were averaged for each barcode across replicates, resulting in a dataset comprising
fitness values for 774 adaptive yeast mutants across all 12 conditions", and the deposited table is that
average (its Replicate column holds the single value "Rep 1" throughout).

Output: /data/rba4/processed/N0422/fitness.npz with F (774 x 12, float), the barcodes and the column names in
the released notebook's own order, 8 single-drug environments then 4 double-drug ones.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import TEST_ENV, TRAIN_ENV

RAW = Path("/data/rba4/raw/N0422/Small_Fitness_Table_all12cond_9may23.csv")
OUT = Path("/data/rba4/processed/N0422")


def main():
    d = pd.read_csv(RAW)
    assert set(d.columns) >= {"barcode", "Condition", "Replicate", "Genotype", "Drug", "Fitness"}, d.columns
    assert d.Replicate.nunique() == 1, "the deposited table is one row per barcode and condition"
    assert d.groupby(["barcode", "Drug"]).size().max() == 1
    M = d.pivot(index="barcode", columns="Drug", values="Fitness")
    cols = TRAIN_ENV + TEST_ENV
    assert set(M.columns) == set(cols), sorted(M.columns)
    M = M[cols]
    assert M.shape == (774, 12), M.shape
    assert not M.isna().any().any()

    geno = d.drop_duplicates("barcode").set_index("barcode").loc[M.index, "Genotype"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "fitness.npz", F=M.to_numpy(float), barcode=np.array(M.index, str),
             env=np.array(cols, str), genotype=np.array(geno, str), n_train_env=len(TRAIN_ENV))
    print(f"{M.shape[0]} mutants x {M.shape[1]} environments -> {OUT / 'fitness.npz'}")
    print("columns:", ", ".join(cols))
    print(M.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
