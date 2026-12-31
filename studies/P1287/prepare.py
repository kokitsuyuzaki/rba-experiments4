"""P1287: GSE45114 series matrix -> samples x probes, each sample standardised over probes.

The paper (3.1.1) uses GSE45114_series_matrix.txt.gz and normalises it "to yield sample profiles with
zero means and unit variances"; equation (3.2) fixes the convention to 1/N sum_i x_ij = 0 and
1/N sum_i x_ij^2 = 1, i.e. population moments over the N probes of each sample.

The series matrix holds 23,232 probes x 49 samples, which is exactly the 269 selected + 22,963
non-selected probes of Table 1 and the 24 tumours + 25 controls of Table 1 ("tissue_type: C, Cancer"
and "tissue_type: P, Pericancerous" of GSE45114; the paper's "healthy controls" for this dataset are
the pericancerous tissues, the only non-tumour samples in the series matrix).

136 of the 1,138,368 values are missing (CapitalBio dropped faint spots). The paper does not say how
they were handled; they are set to the sample's own mean, i.e. 0 after standardisation. This is a
per-sample operation and is recorded as an assumption in meta.yaml.
"""
import gzip, io
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/P1287"), Path("/data/rba4/processed/P1287")
OUT.mkdir(parents=True, exist_ok=True)


def series_matrix(path):
    text = gzip.open(path, "rt", errors="replace").read().split("\n")
    s = text.index("!series_matrix_table_begin") + 1
    e = text.index("!series_matrix_table_end")
    expr = pd.read_csv(io.StringIO("\n".join(text[s:e])), sep="\t", index_col=0)
    expr.columns = [c.strip('"') for c in expr.columns]
    return expr, text


def main():
    expr, text = series_matrix(RAW / "GSE45114_series_matrix.txt.gz")
    assert expr.shape == (23232, 49), expr.shape

    line = [l for l in text if l.startswith("!Sample_characteristics_ch1") and "tissue_type" in l][0]
    tissue = [x.strip('"').split(": ", 1)[1] for x in line.split("\t")[1:]]
    y = np.array([1 if t.startswith("C,") else 0 for t in tissue])          # 1 = HCC tumour, 0 = control
    assert (y == 1).sum() == 24 and (y == 0).sum() == 25, np.bincount(y)

    Z = expr.T.astype(float)                                                # samples x probes
    n_missing = int(Z.isna().sum().sum())
    mu, sd = Z.mean(axis=1), Z.std(axis=1, ddof=0)                          # per sample, over probes
    Z = Z.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)
    # filling with the sample mean keeps the mean at 0; it lowers the sd of the 51 affected samples by
    # at most (n_missing_in_that_sample / 23232), which is below 1e-4 everywhere.
    assert np.allclose(Z.mean(1), 0, atol=1e-10)
    assert np.allclose(Z.std(1, ddof=0), 1, atol=1e-3), float(np.abs(Z.std(1, ddof=0) - 1).max())

    Z.to_pickle(OUT / "expr.pkl")
    pd.Series(y, index=Z.index, name="y").to_csv(OUT / "labels.tsv", sep="\t")
    print(f"GSE45114 {Z.shape} tumour={int((y == 1).sum())} control={int((y == 0).sum())} "
          f"missing_values={n_missing}")


if __name__ == "__main__":
    main()
