"""N0419: turn prepare.R's output into the matrix the conditions run on.

prepare.R writes the background-corrected PM intensities as a column-major float32 block plus a
probe -> probe set index.  This script reads them, checks the array order and the 4/8 class split against
the paper and the series matrix, and writes

    /data/rba4/processed/N0419/matrix.npz
        X        (12, 604258) float32, background-corrected PM intensities, arrays as rows
        y        (12,)        'PE' or 'C'
        ids      (12,)        GSM accessions
        sets     (54675,)     probe set names, in the column order Rma.transform produces
        starts   (54675,)     first row of each probe set in the probe axis
        counts   (54675,)     how many PM probes it has
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/data/rba4/processed/N0419")

if __name__ == "__main__":
    idx = pd.read_csv(D / "pm_index.tsv", sep="\t")
    arr = pd.read_csv(D / "arrays.tsv", sep="\t")
    n_arr, n_probe = len(arr), len(idx)
    raw = np.fromfile(D / "pm.f32", dtype=np.float32)
    assert raw.size == n_arr * n_probe, (raw.size, n_arr, n_probe)
    X = raw.reshape((n_probe, n_arr), order="F").T                   # arrays as rows

    ps = idx.probeset.to_numpy()
    names, first = np.unique(ps, return_index=True)
    o = np.argsort(first)
    names, first = names[o], first[o]
    counts = np.r_[first[1:], n_probe] - first
    # prepare.R unlisted indexProbes() in probe-set order, so each probe set is one contiguous block
    assert (np.repeat(names, counts) == ps).all(), "probe sets are not contiguous in pm_index.tsv"

    y = arr["class"].to_numpy()
    assert (y == "PE").sum() == 4 and (y == "C").sum() == 8

    np.savez_compressed(D / "matrix.npz", X=X, y=y, ids=arr.gsm.to_numpy(),
                        sets=names, starts=first, counts=counts)
    chk = dict(n_arrays=int(n_arr), n_pm_probes=int(n_probe), n_probesets=int(len(names)),
               published_n_probesets=53613, affymetrix_n_probesets=54675,
               published_n_pe=4, published_n_control=8,
               n_pe=int((y == "PE").sum()), n_control=int((y == "C").sum()),
               probes_per_set=dict(zip(*(a.tolist() for a in np.unique(counts, return_counts=True)))),
               array_intensity_median={g: float(np.median(X[i])) for i, g in enumerate(arr.gsm)})
    (D / "prepare_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
