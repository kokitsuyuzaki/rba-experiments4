"""N0097: GSE7123 series matrix (MAS5, per-array global scaling) -> a patients x 6 time points x 22283 tensor.

The series matrix is the matrix that goes *into* the cohort-wide quantile normalisation: MAS5 scaling to a
target intensity of 1000 is a per-array transform and so is not itself a leak. Quantile normalisation, the
log2 transform and the presence filter are applied in run.py, as fitted steps.

Labels come from the Sample_characteristics field, "ID_<n>_TimePt_<d>_Race_<AA|CA>_Resp_<Marked|Intermediate|Poor>".
Marked and Intermediate are the paper's "good" response, Poor is "poor"; this reproduces the paper's counts
(58 patients with all six time points, 348 arrays, CA 17 good / 13 poor, AA 19 good / 9 poor).
"""
import gzip, re
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0097")
OUT = Path("/data/rba4/processed/N0097"); OUT.mkdir(parents=True, exist_ok=True)
DAYS = [0, 1, 2, 7, 14, 28]

# ---- sample annotation ----
hdr = {}
with gzip.open(RAW / "GSE7123_series_matrix.txt.gz", "rt", errors="replace") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        k = line.split("\t")[0]
        if k in ("!Sample_geo_accession", "!Sample_characteristics_ch1"):
            hdr[k] = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]

# the last characteristics value of the deposited file runs into the next header line without a newline
# ("..._Resp_Marked!Sample_platform_id = GPL96"), so the pattern is anchored only at the start
pat = re.compile(r"^ID_(\d+)_TimePt_(\d+)_Race_(AA|CA)_Resp_(Marked|Intermediate|Poor)")
ann = []
for gsm, ch in zip(hdr["!Sample_geo_accession"], hdr["!Sample_characteristics_ch1"]):
    m = pat.match(ch)
    assert m, ch
    ann.append(dict(gsm=gsm, patient=int(m.group(1)), day=int(m.group(2)),
                    race=m.group(3), resp=m.group(4)))
A = pd.DataFrame(ann)
A["label"] = np.where(A.resp == "Poor", "poor", "good")
print(f"{len(A)} arrays, {A.patient.nunique()} patients")

complete = sorted(p for p, g in A.groupby("patient") if set(g.day) == set(DAYS) and len(g) == 6)
print(f"patients with all six time points: {len(complete)}  ({len(complete) * 6} arrays)")
P = A[A.patient.isin(complete)].drop_duplicates("patient").set_index("patient").loc[complete]
print(pd.crosstab(P.race, P.label))

# ---- expression ----
E = pd.read_csv(RAW / "GSE7123_series_matrix.txt.gz", sep="\t", comment="!", index_col=0,
                low_memory=False)
E = E.dropna(how="all")
print("series matrix:", E.shape)
assert E.shape[0] == 22283, E.shape

gsm_of = {(r.patient, r.day): r.gsm for r in A.itertuples()}
probes = np.array(E.index)
T = np.empty((len(complete), len(DAYS), len(probes)), dtype=np.float32)
for i, p in enumerate(complete):
    for j, d in enumerate(DAYS):
        T[i, j] = E[gsm_of[(p, d)]].to_numpy(dtype=np.float32)
print("tensor:", T.shape, "min", float(T.min()), "max", float(T.max()), "NaN", int(np.isnan(T).sum()))

np.save(OUT / "mas5.npy", T)
np.save(OUT / "probes.npy", probes)
P.reset_index()[["patient", "gsm", "race", "resp", "label"]].to_csv(OUT / "patients.csv", index=False)
pd.Series(DAYS).to_csv(OUT / "days.csv", index=False, header=False)
print("wrote", OUT)
