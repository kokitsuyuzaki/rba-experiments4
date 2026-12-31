"""N0431: turn prepare.R's output into the matrix the conditions run on.

Writes /data/rba4/processed/N0431/matrix.npz with

    X        (37, 604258) float32, background-corrected PM intensities, arrays as rows
    ids      (37,)        GSM accessions
    tissue   (37,)        'FTEn', 'FTEb' or 'HGSC'
    cycle    (37,)        'Luteal', 'Follicular' or '' for the carcinomas
    sets     (54675,)     probe set names, in the column order Rma.transform produces
    starts   (54675,)     first row of each probe set in the probe axis
    counts   (54675,)     how many PM probes it has

and checks the three analysis sets of Table 1 that are reconstructible from the deposit:
dataset A (24 non-malignant FTE versus 13 HGSC), dataset B (12 FTEn versus 12 FTEb) and dataset C
(12 luteal versus 12 follicular FTE).  Dataset D, the four FTEb(S) cases against the other eight luteal
samples, is not: which four samples formed that subgroup comes from Tone et al. (2008) and is marked only
by asterisks in this paper's figures.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/data/rba4/processed/N0431")

if __name__ == "__main__":
    idx = pd.read_csv(D / "pm_index.tsv", sep="\t")
    arr = pd.read_csv(D / "arrays.tsv", sep="\t", keep_default_na=False)
    n_arr, n_probe = len(arr), len(idx)
    raw = np.fromfile(D / "pm.f32", dtype=np.float32)
    assert raw.size == n_arr * n_probe, (raw.size, n_arr, n_probe)
    X = raw.reshape((n_probe, n_arr), order="F").T

    ps = idx.probeset.to_numpy()
    names, first = np.unique(ps, return_index=True)
    o = np.argsort(first)
    names, first = names[o], first[o]
    counts = np.r_[first[1:], n_probe] - first
    assert (np.repeat(names, counts) == ps).all(), "probe sets are not contiguous in pm_index.tsv"

    tissue = arr.tissue.to_numpy()
    cycle = np.where(arr.cycle.to_numpy() == "NA", "", arr.cycle.to_numpy())
    assert (tissue == "HGSC").sum() == 13 and (tissue != "HGSC").sum() == 24
    assert (cycle == "Luteal").sum() == 12 and (cycle == "Follicular").sum() == 12

    np.savez_compressed(D / "matrix.npz", X=X, ids=arr.gsm.to_numpy(), tissue=tissue, cycle=cycle,
                        sets=names, starts=first, counts=counts)
    chk = dict(n_arrays=int(n_arr), n_pm_probes=int(n_probe), n_probesets=int(len(names)),
               published_n_probesets_gpl570=54613, affymetrix_n_probesets=54675,
               dataset_A=dict(published="24 non-malignant FTE + 13 HGSC = 37",
                              n_fte=int((tissue != "HGSC").sum()), n_hgsc=int((tissue == "HGSC").sum())),
               dataset_B=dict(published="12 FTEn + 12 FTEb = 24",
                              n_ften=int((tissue == "FTEn").sum()), n_fteb=int((tissue == "FTEb").sum())),
               dataset_C=dict(published="12 luteal + 12 follicular = 24",
                              n_luteal=int((cycle == "Luteal").sum()),
                              n_follicular=int((cycle == "Follicular").sum())),
               dataset_D="not reconstructible: the FTEb(S) membership is not in the deposit",
               probes_per_set=dict(zip(*(a.tolist() for a in np.unique(counts, return_counts=True)))))
    (D / "prepare_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
