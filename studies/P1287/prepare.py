"""P1287: GEO series matrices -> samples x probes, each sample standardised over the probes.

The paper (Section 3.1) uses the `*_series_matrix.txt.gz` files and normalises them "to yield sample
profiles with zero means and unit variances"; the convention of Section 3.2 fixes this to
1/N sum_i x_ij = 0 and 1/N sum_i x_ij^2 = 1, i.e. population moments over the N probes of each sample.
No further normalisation is applied ("No further normalizations were applied, as the profiles had already
been normalized by the original researchers"), and GSE36915 is not one of the two profiles the paper
reconverts from log2, so neither matrix is transformed further.

Two of the paper's twelve profiles are prepared, both for hepatocellular carcinoma:
  GSE45114  mRNA,  23,232 probes x 49 samples = Table 1's 269 + 22,963 probes, 24 tumours + 25 controls
  GSE36915  miRNA,  1,145 probes x 89 samples = Table 1's  58 +  1,087 probes, 68 tumours + 21 controls
In GSE45114 the tumours are "tissue_type: C, Cancer" and the controls the pericancerous tissues
("tissue_type: P, Pericancerous"), the only non-tumour samples in that series; in GSE36915 the groups are
"disease status: Tumor" and "Non-tumor".

136 of GSE45114's 1,138,368 values are missing (faint spots were dropped by the submitters). The paper
does not say how they were handled; they are set to the sample's own mean, i.e. 0 after standardisation.
This is a per-sample operation and is recorded as an assumption in meta.yaml. GSE36915 has none.
"""
import gzip, io
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/P1287"), Path("/data/rba4/processed/P1287")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    # accession: (characteristic key, value prefix that marks a tumour, expected shape, expected counts)
    "GSE45114": dict(key="tissue_type", tumour="C,", shape=(23232, 49), counts=(24, 25), kind="mRNA"),
    "GSE36915": dict(key="disease status", tumour="Tumor", shape=(1145, 89), counts=(68, 21), kind="miRNA"),
}


def series_matrix(path):
    text = gzip.open(path, "rt", errors="replace").read().split("\n")
    s = text.index("!series_matrix_table_begin") + 1
    e = text.index("!series_matrix_table_end")
    expr = pd.read_csv(io.StringIO("\n".join(text[s:e])), sep="\t", index_col=0)
    expr.columns = [c.strip('"') for c in expr.columns]
    return expr, text


def one(acc, spec):
    expr, text = series_matrix(RAW / f"{acc}_series_matrix.txt.gz")
    assert expr.shape == spec["shape"], (acc, expr.shape)

    line = [l for l in text if l.startswith("!Sample_characteristics_ch1") and spec["key"] in l][0]
    value = [x.strip('"').split(": ", 1)[1] for x in line.split("\t")[1:]]
    y = np.array([1 if v.startswith(spec["tumour"]) else 0 for v in value])          # 1 = tumour
    assert ((y == 1).sum(), (y == 0).sum()) == spec["counts"], (acc, np.bincount(y))

    Z = expr.T.astype(float)                                                         # samples x probes
    n_missing = int(Z.isna().sum().sum())
    mu, sd = Z.mean(axis=1), Z.std(axis=1, ddof=0)                                   # per sample, over probes
    Z = Z.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)
    # filling with the sample mean keeps the mean at 0; it lowers the sd of the affected samples by at most
    # (missing values in that sample / number of probes), which is below 1e-4 everywhere.
    assert np.allclose(Z.mean(1), 0, atol=1e-10)
    assert np.allclose(Z.std(1, ddof=0), 1, atol=1e-3), float(np.abs(Z.std(1, ddof=0) - 1).max())

    Z.to_pickle(OUT / f"expr_{acc}.pkl")
    pd.Series(y, index=Z.index, name="y").to_csv(OUT / f"labels_{acc}.tsv", sep="\t")
    print(f"{acc} ({spec['kind']}) {Z.shape} tumour={int((y == 1).sum())} control={int((y == 0).sum())} "
          f"missing_values={n_missing}")


def main():
    for acc, spec in DATASETS.items():
        one(acc, spec)


if __name__ == "__main__":
    main()
