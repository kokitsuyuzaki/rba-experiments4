"""N0119: GSE149440 CEL files -> the probe-level PM matrix that goes into RMA, plus the sample table.

What this script produces under /data/rba4/processed/N0119/:
  pm_cell0.npy, pm_group.npy, probesets.txt   the brainarray ENTREZG definition: 3,579,193 PM cells in
                                              32,830 probe sets (written by the index step below)
  pm/<GSM>.f32                                one file per array, written by read_cel.R
  pm_array.f32                                (735 arrays x 3,579,193 probes), float32, array-major
  samples.csv                                 gestational age, the challenge train flag, batch, individual
  deposited.npy, deposited_genes.txt          the gene-level matrix GEO distributes, for the check that
                                              the RMA implemented here agrees with the authors' own

`read_cel.R` must have been run first (four workers: `Rscript read_cel.R <w> 4`).
"""
import gzip, sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("/data/rba4/processed/N0119")
RAW = Path("/data/rba4/raw/N0119")
NCOL = 2680
N_PROBES = 3579193


def build_index():
    d = pd.read_csv(OUT / "cdf/GPL28460_hta20_Hs_ENTREZG_probe_tab.txt.gz", sep="\t",
                    usecols=["Probe Set Name", "Probe X", "Probe Y"])
    d = d.sort_values(["Probe Set Name"], kind="stable").reset_index(drop=True)
    sets, codes = np.unique(d["Probe Set Name"].values, return_inverse=True)
    cell = d["Probe Y"].values.astype(np.int64) * NCOL + d["Probe X"].values.astype(np.int64)
    np.save(OUT / "pm_cell0.npy", cell)
    np.save(OUT / "pm_group.npy", codes.astype(np.int32))
    (cell + 1).astype(np.int32).tofile(OUT / "pm_cell1.bin")      # 1-based, for affxparser
    (OUT / "probesets.txt").write_text("\n".join(sets) + "\n")
    print(f"{len(cell)} PM cells in {len(sets)} probe sets")


def samples():
    keys = ("!Sample_geo_accession", "!Sample_characteristics_ch1")
    got = {}
    with gzip.open(RAW / "GSE149440_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            k = line.split("\t")[0]
            if k in keys:
                got.setdefault(k, []).append([v.strip().strip('"')
                                              for v in line.rstrip("\n").split("\t")[1:]])
    # the characteristics rows are not one field per row in this series, so each cell is read as its
    # own "key: value" pair and collected per sample
    gsms = got["!Sample_geo_accession"][0]
    rec = [{} for _ in gsms]
    for row in got["!Sample_characteristics_ch1"]:
        for j, v in enumerate(row):
            if ":" in v:
                k, val = v.split(":", 1)
                rec[j][k.strip()] = val.strip()
    S = pd.DataFrame(rec)
    S.insert(0, "gsm", gsms)
    S["gestational_age"] = pd.to_numeric(S["gestational age"], errors="coerce")
    S["train"] = pd.to_numeric(S["train"], errors="coerce").astype(int)
    S["batch"] = pd.to_numeric(S["batch"], errors="coerce").astype(int)
    return S


def assemble(S):
    f = OUT / "pm_array.f32"
    M = np.memmap(f, np.float32, "w+", shape=(len(S), N_PROBES))
    for i, g in enumerate(S.gsm):
        p = OUT / "pm" / f"{g}.f32"
        assert p.exists() and p.stat().st_size == 4 * N_PROBES, p
        M[i] = np.fromfile(p, np.float32)
        if i % 100 == 0:
            print(f"  {i}/{len(S)}", flush=True)
    M.flush()
    print("wrote", f, M.shape)


def deposited():
    E = pd.read_csv(RAW / "GSE149440_series_matrix.txt.gz", sep="\t", comment="!", index_col=0,
                    low_memory=False).dropna(how="all")
    print("deposited gene matrix:", E.shape)
    np.save(OUT / "deposited.npy", E.to_numpy(dtype=np.float32))
    (OUT / "deposited_genes.txt").write_text("\n".join(map(str, E.index)) + "\n")
    (OUT / "deposited_samples.txt").write_text("\n".join(map(str, E.columns)) + "\n")
    return E


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("all", "index"):
        build_index()
    S = samples()
    S.to_csv(OUT / "samples.csv", index=False)
    print(f"{len(S)} samples; train {int((S.train == 1).sum())} / test {int((S.train == 0).sum())}; "
          f"{S.individual.nunique()} individuals; {S.batch.nunique()} batches")
    print("gestational age:", S.gestational_age.describe().round(2).to_dict())
    print("patients in both parts:",
          len(set(S.individual[S.train == 1]) & set(S.individual[S.train == 0])))
    if step in ("all", "deposited"):
        deposited()
    if step in ("all", "assemble"):
        assemble(S)
