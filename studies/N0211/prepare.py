"""N0211 — build the GSTRIDE cohort, the 25 model features and the per-subject mean gait waveforms.

Sources (already fetched, see studies/N0211/downloads.tsv):
  /data/rba4/raw/N0211/GSTRIDE_DDBB.xlsx        the clinical / gait-parameter table
  /data/rba4/raw/N0211/GSTRIDE_database.zip     raw foot IMU signals + stride segmentation

Nothing here is fitted across subjects.  Every quantity written out is either a column of the deposited
table or a function of one subject's own signal, so prepare.py introduces no leak of its own; the three
fitted steps (imputation, standardisation, phenotype clustering) all live in pipeline.py as rba4 Stages.

Cohort rule.  The paper says it "utilized data from the 146 participants recorded with the 104 Hz custom
IMU to ensure signal consistency" (2.1. Dataset).  The deposited table holds 163 participants; 153 carry
device "CSIC" (the 104 Hz custom unit) and 10 carry "Gaitup" (the 128 Hz commercial unit).  Of the 153
CSIC participants, 5 are marked "No raw data" in the Notes column and have no file in _IMU/, leaving
**148**.  That is the closest rule the deposited data supports and it is the one used here; the paper's
146 is two fewer and its phenotype table implies 73 fallers, against the 79 of these 148, so the exact
cohort cannot be recovered.  Recorded as an assumption (METHOD_UNDERSPECIFIED, fidelity F3).
"""
from __future__ import annotations
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

RAW = Path("/data/rba4/raw/N0211")
OUT = Path("/data/rba4/processed/N0211")
XLSX = RAW / "GSTRIDE_DDBB.xlsx"
ZIP = RAW / "GSTRIDE_database.zip"

FS = 104.0          # the custom IMU's sampling rate, stated in 2.1. Dataset
LOWPASS_HZ = 4.0    # "The signals were pre-processed with a 4 Hz low-pass filter" (2.1. Dataset)
NORM_LEN = 100      # strides are time-normalised to a uniform length; the paper does not give the length

# Table 1's 25 features, in the table's order, mapped to the deposited column names.  The count matches
# Table A1's "Network Structure / Input Layer = 25" for every phenotype, which is what fixes the feature
# set: age and height are not among them (they enter the clustering as "basic data", 2.3.3).
FEATURES = {
    "Cadence":            "mean_Cadence[steps/min](steps/min)",
    "Step Speed":         "mean_Stride_Velocity[m/s]",
    "Stride Length":      "mean_StrideLength[m]",
    "Clearance":          "mean_Clearance[m]",
    "Total Distance":     "Distance (m)",
    "Total Time":         "Time (min)",
    "Total Strides":      "Strides",
    "Swing":              "mean_Per_Swing[%CD]",
    "Load":               "mean_Per_Loading[%Stance]",
    "Foot Flat":          "mean_Per_FootFlat[%Stance]",
    "Push":               "mean_Per_Pushing[%Stance]",
    "Stride Time":        "mean_CycleDuration[s]",
    "Toe-off Angle":      "mean_PitchTO[degrees]",
    "Heel Strike Angle":  "mean_PitchHS[degrees]",
    "Stride Time STD":    "std_CycleDuration[s]",
    "Stride Length STD":  "std_StrideLength[m]",
    "Clearance STD":      "std_Clearance[m]",
    "3D Path":            "mean_PathLength3D[%SL]",
    "2D Path":            "mean_PathLength2D[%SL]",
    "GDS":                "Global Deterioration Scale (GDS) questionnaire (index)",
    "Frailty Assessment": "Frailty assessment (index)",
    "Short FES-I":        "Short FES-I assessment (index)",
    "SPPB Assessment":    "SPPB assessment (index)",
    "4 m Gait Speed":     "Gait speed (m/s)",
    "TUG time":           "Time duration TUG test (s)",
}
FALL_COL = "Falls during the last year - prior to test (YES/NO)"
AXES = ["accY[m/s^2]", "accZ[m/s^2]", "gyrX[rad/s]"]   # 2.3.1: Y-accel, Z-accel, X-gyro


def age_midpoint(s):
    """The deposited age is a 5-year range string such as '80-84'; its midpoint is used."""
    out = []
    for v in s:
        m = re.findall(r"\d+", str(v))
        out.append((int(m[0]) + int(m[1])) / 2 if len(m) >= 2 else (float(m[0]) if m else np.nan))
    return np.asarray(out, float)


def cohort():
    d = pd.read_excel(XLSX, header=1)
    d = d[d["Test index"].notna()].copy()            # drop the trailing legend row
    d["sid"] = d["ID (VNNN)"].astype(str).str.strip()
    d["device"] = d["Type of device (CSIC/Gaitup)"].astype(str).str.strip()
    d["fall"] = d[FALL_COL].astype(str).str.strip()
    with zipfile.ZipFile(ZIP) as z:
        have = {re.search(r"V\d+", x).group(0) for x in z.namelist()
                if x.startswith("_IMU/") and x.endswith(".csv")}
    keep = (d.device == "CSIC") & d.sid.isin(have)
    report = dict(
        n_deposited=int(len(d)),
        n_csic=int((d.device == "CSIC").sum()),
        n_gaitup=int((d.device == "Gaitup").sum()),
        n_csic_without_raw=int(((d.device == "CSIC") & ~d.sid.isin(have)).sum()),
        csic_without_raw=sorted(d.loc[(d.device == "CSIC") & ~d.sid.isin(have), "sid"]),
        n_cohort=int(keep.sum()),
        paper_n=146,
    )
    return d[keep].reset_index(drop=True), report


def mean_waveform(z, sid):
    """One subject's three representative stride curves, 3 x NORM_LEN.  Uses only this subject's signal."""
    sig = pd.read_csv(io.BytesIO(z.read(f"_IMU/{sid}.csv")))
    seg = pd.read_csv(io.BytesIO(z.read(f"_GAIT/_SEGMENTATION/{sid}_GAIT_SEGMENTATION.csv")))
    b, a = butter(4, LOWPASS_HZ / (FS / 2), btype="low")
    X = np.column_stack([filtfilt(b, a, sig[c].to_numpy(float)) for c in AXES])
    grid = np.linspace(0.0, 1.0, NORM_LEN)
    acc, n = np.zeros((len(AXES), NORM_LEN)), 0
    for i0, i1 in zip(seg["HS_ini[sample]"].to_numpy(int), seg["HS_fin[sample]"].to_numpy(int)):
        if i1 <= i0 + 2 or i1 > len(X):
            continue
        w = X[i0:i1]
        t = np.linspace(0.0, 1.0, len(w))
        acc += np.column_stack([np.interp(grid, t, w[:, j]) for j in range(len(AXES))]).T
        n += 1
    assert n > 0, sid
    return acc / n, n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, report = cohort()
    missing = [k for k, v in FEATURES.items() if v not in d.columns]
    assert not missing, missing

    X = d[[FEATURES[k] for k in FEATURES]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = (d.fall == "YES").astype(int).to_numpy()
    age = age_midpoint(d["Age (range of years)"])
    height = pd.to_numeric(d["Height (m)"], errors="coerce").to_numpy(float)

    W, strides = [], []
    with zipfile.ZipFile(ZIP) as z:
        for sid in d.sid:
            w, n = mean_waveform(z, sid)
            W.append(w)
            strides.append(n)
    W = np.stack(W)                                   # (n_subjects, 3, NORM_LEN)

    report.update(
        n_features=int(X.shape[1]),
        feature_names=list(FEATURES),
        n_fallers=int(y.sum()),
        n_nonfallers=int((1 - y).sum()),
        paper_implied_fallers=73,
        paper_phenotype_sizes=[39, 34, 40, 33],
        missing_cells=int(np.isnan(X).sum()),
        age_mean=float(np.nanmean(age)), age_sd=float(np.nanstd(age, ddof=1)),
        paper_age="82.6 +/- 6.2",
        strides_per_subject=dict(min=int(min(strides)), median=int(np.median(strides)), max=int(max(strides))),
        waveform_shape=list(W.shape), norm_len=NORM_LEN, lowpass_hz=LOWPASS_HZ, fs=FS,
    )

    np.savez_compressed(OUT / "data.npz", X=X, y=y, age=age, height=height, W=W,
                        sid=d.sid.to_numpy(), features=np.array(list(FEATURES)))
    (OUT / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
