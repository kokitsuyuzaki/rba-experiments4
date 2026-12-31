"""N0516 (doi:10.1038/s41598-024-65161-7): the cleaned single-cell feature matrix, exactly as the released
code builds it.

`data/HI_features.dat` in the authors' repository holds 1932 single cells (1308 beta, 624 alpha) with 155
columns. The released `celltype_classification.py` then does, in this order:

    df = pd.concat([df, df_todrop]).drop_duplicates(subset=list(df_todrop.columns), keep=False)
    x, y = Get_XY_FromDataFrame(df, 'cell_type');  x = x.iloc[:, 3:];  x = x.drop(labels='sex', axis=1)
    x, y = DatasetCleaning(x, y)          # glucose 2mM/16mM -> 0/1, alpha/beta -> 0/1, x.fillna(0)

which leaves the 861 cells the paper reports ("excluding over a thousand cells, resulting in a cleaned dataset
with 861 cells") and 151 features. The exclusion list `ErrorAnalysis_rowstodrop.csv` is the manual review the
Materials and methods describe; it is label-free in the sense that matters here - it is a list of cells, not a
rule fitted to the data - so it is applied once and held identical in every condition.

`fillna(0)` is a per-sample constant and carries nothing between samples, so it also stays outside the
conditions; the paper's own reason for it is that a NaN means "absence of NAD(P)H or lipofuscin".

Writes /data/rba4/processed/N0516/cells.tsv: label (1 = beta), islet, date and the 151 features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0516")
OUT = Path("/data/rba4/processed/N0516")


def pair_ids(df):
    """The physical cell behind each of the 1932 rows.

    Every islet was imaged twice - "islets were stimulated with glucose to reach a final concentration of
    16.7 mM and imaged again after 3-5 min with the same protocol" - and within each (date, islet, cell type)
    the deposited `cell_number` runs 0..n-1 over the 2 mM image and n..2n-1 over the 16.7 mM image, in matched
    order. So row i of the low-glucose block and row i of the high-glucose block are the same cell, which is
    confirmed below by the morphology: matched cell_area correlates at r = 0.97 across the pair against
    r = 0.00 for a shuffled pairing. This must be computed on all 1932 rows, before the cleaning drops any,
    because n is a property of the original image.
    """
    pid = pd.Series(index=df.index, dtype=object)
    for k, g in df.groupby(["date", "islet", "cell_type"], sort=False):
        lo = g[g.glucose == "2mM"].sort_values("cell_number").index
        hi = g[g.glucose == "16mM"].sort_values("cell_number").index
        assert len(lo) == len(hi), (k, len(lo), len(hi))
        for j, (a, b) in enumerate(zip(lo, hi)):
            pid[a] = pid[b] = f"{k[0]}_{k[1]}_{k[2]}_{j}"
    assert pid.notna().all() and pid.value_counts().eq(2).all()
    return pid


def build():
    df = pd.read_csv(RAW / "HI_features.dat")
    df["cell"] = pair_ids(df)
    todrop = pd.read_csv(RAW / "ErrorAnalysis_rowstodrop.csv")
    clean = pd.concat([df.drop(columns=["cell"]), todrop]).drop_duplicates(
        subset=list(todrop.columns), keep=False)
    clean = clean.join(df["cell"])
    x = clean.drop(columns=["cell_type", "cell"]).iloc[:, 3:].drop(columns=["sex"])
    x = x.replace({"glucose": {"2mM": 0, "16mM": 1}}).fillna(0)
    y = (clean["cell_type"].to_numpy() == "beta").astype(int)
    return df, clean, x, y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, clean, x, y = build()
    print("HI_features.dat", df.shape, df.cell_type.value_counts().to_dict(),
          "(paper: 1932 cells, 1308 beta, 624 alpha)")
    print("exclusion list", todrop_shape := pd.read_csv(RAW / "ErrorAnalysis_rowstodrop.csv").shape)
    print("cleaned", clean.shape, clean.cell_type.value_counts().to_dict(), "(paper: 861 cells)")
    print("features", x.shape[1], "(paper: 151)")
    assert len(clean) == 861 and x.shape[1] == 151, (len(clean), x.shape)
    assert not x.isna().any().any()
    assert np.isfinite(x.to_numpy(float)).all()

    # the authors' own saved split, which settles the order of operations
    yt = pd.read_csv(RAW / "released_Y_train.csv").iloc[:, -1]
    ys = pd.read_csv(RAW / "released_Y_test.csv").iloc[:, -1]
    print("released Y_train", yt.value_counts().to_dict(), " Y_test", ys.value_counts().to_dict())
    nb, na = int((y == 1).sum()), int((y == 0).sum())
    print(f"cleaned beta {nb} alpha {na}; a stratified 25% test split of them is "
          f"{round(nb * 0.25)} beta and {round(na * 0.25)} alpha, and the training remainder is "
          f"{nb - round(nb * 0.25)} beta and {na - round(na * 0.25)} alpha")

    out = x.copy()
    out.insert(0, "label", y)
    out.insert(1, "islet", clean["islet"].to_numpy())
    out.insert(2, "date", clean["date"].to_numpy())
    out.insert(3, "cell_number", clean["cell_number"].to_numpy())
    out.insert(4, "cell", clean["cell"].to_numpy())
    out.to_csv(OUT / "cells.tsv", sep="\t", index=False)
    print("islets", out.groupby("islet").size().to_dict())
    n = out.groupby("cell").size()
    print(f"physical cells behind the 861 rows: {len(n)}; rows per cell {n.value_counts().to_dict()} "
          f"(1932 raw rows are 966 cells imaged at 2.2 mM and again at 16.7 mM)")
    # the pairing is an inference from the numbering, so it is checked rather than asserted
    w = clean.pivot_table(index="cell", columns="glucose", values="cell_area")
    w = w.dropna()
    r_match = float(np.corrcoef(w["2mM"], w["16mM"])[0, 1])
    r_shuf = float(np.corrcoef(w["2mM"], np.random.default_rng(0).permutation(w["16mM"].to_numpy()))[0, 1])
    print(f"cell_area across the pair: matched r={r_match:.3f}, shuffled r={r_shuf:.3f} "
          f"({len(w)} cells with both images surviving the cleaning)")
    assert r_match > 0.9 > abs(r_shuf)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
