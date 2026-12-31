"""N0239 (doi:10.1038/s41598-020-73942-z): the mouse blood microarray cohort of GSE124688.

The released notebook (https://github.com/remi10001/TB,
"Time Since Infection_Submission_Streamlinedcode.ipynb", cells 13-23) reads the GSM VALUE column -- the
BeadStudio average-normalised signal, i.e. the series matrix -- together with the per-probe Detection P
values, and then filters, quantile normalises and log2-transforms.  The Detection P values are not in the
series matrix, so they are taken from the non-normalised supplementary file, which carries both the raw
signal and the Detection P value for every array.

Writes /data/rba4/processed/N0239/{value.pkl, detp.pkl, raw.pkl, pheno.tsv}.
"""
import gzip
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0239")
OUT = Path("/data/rba4/processed/N0239"); OUT.mkdir(parents=True, exist_ok=True)


def series_matrix(path):
    meta, hdr = {}, None
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_"):
                k = line.split("\t", 1)[0][1:]
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                meta.setdefault(k, []).append(v)
            elif line.startswith("!series_matrix_table_begin"):
                hdr = [x.strip().strip('"') for x in next(f).rstrip("\n").split("\t")]
                break
    X = pd.read_csv(path, sep="\t", comment="!", header=None, names=hdr, low_memory=False, on_bad_lines="skip")
    X = X[X[hdr[0]].notna() & ~X[hdr[0]].astype(str).str.startswith("!")]
    X = X.set_index(hdr[0]).apply(pd.to_numeric, errors="coerce")
    return X, meta


def non_normalized(path):
    """Raw signal and Detection P value columns of GSE124688_non-normalized.txt.gz."""
    skip = 0
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            skip += 1
            if line.startswith("ID_REF"):
                hdr = line.rstrip("\n").split("\t"); break
    cols = [f"{c}#{i}" for i, c in enumerate(hdr)]           # the file repeats "Detection Pval"
    T = pd.read_csv(path, sep="\t", skiprows=skip, header=None, names=cols, low_memory=False)
    T = T[T[cols[0]].notna()].set_index(cols[0])
    cols = list(T.columns)
    sig, det = {}, {}
    for i, c in enumerate(cols):
        name = c.rsplit("#", 1)[0]
        if name.startswith("Detection"): continue
        sig[name] = pd.to_numeric(T[c], errors="coerce")
        nxt = cols[i + 1] if i + 1 < len(cols) else None
        if nxt is not None and nxt.rsplit("#", 1)[0].startswith("Detection"):
            det[name] = pd.to_numeric(T[nxt], errors="coerce")
    return pd.DataFrame(sig), pd.DataFrame(det)


def main():
    V, meta = series_matrix(RAW / "GSE124688_series_matrix.txt.gz")
    gsm = meta["Sample_geo_accession"][0]
    title = dict(zip(gsm, meta["Sample_title"][0]))
    ch = {}
    for v in meta["Sample_characteristics_ch1"]:
        key = v[0].split(":", 1)[0].strip().lower().replace(" ", "_")
        ch[key] = [x.split(":", 1)[1].strip() for x in v]
    P = pd.DataFrame(ch, index=gsm)
    P["title"] = [title[g] for g in gsm]
    P["day"] = P["time_point_days"].astype(int)
    P["infected"] = P["infection_status"] == "Mtb"
    P["stage"] = np.where(P["day"] <= 60, "early", "late")
    print(P.groupby(["infected", "stage"]).size().to_string())

    S, D = non_normalized(RAW / "GSE124688_non-normalized.txt.gz")
    # the non-normalised file is keyed by array title; map to GSM
    back = {t: g for g, t in title.items()}
    missing = [c for c in S.columns if c not in back]
    assert not missing, missing
    S.columns = [back[c] for c in S.columns]; D.columns = [back[c] for c in D.columns]
    common = V.index.intersection(D.index)
    print("probes: series matrix", V.shape, "non-normalised", S.shape, "common", len(common))
    V, S, D = V.loc[common, gsm], S.loc[common, gsm], D.loc[common, gsm]
    V.to_pickle(OUT / "value.pkl"); S.to_pickle(OUT / "raw.pkl"); D.to_pickle(OUT / "detp.pkl")
    P.to_csv(OUT / "pheno.tsv", sep="\t")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
