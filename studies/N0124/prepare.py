"""N0124: parse the deposited fungal Raman database into a matrix plus labels.

Input : /data/rba4/raw/N0124/Database_fungi_2022.csv  (115,129 rows x 965 columns)
        5 metadata columns (Sample, Instru, Strain, Species, Genus) + 960 spectral channels
        on a fixed 349.366-1899.92 cm-1 axis shared by the two spectrometers.
Output: /data/rba4/processed/N0124/{X.npy, meta.tsv, wavenumbers.npy, prepare_check.json}

The deposited spectra are already quality-controlled, cosmic-ray corrected, polyline
baseline-subtracted and area-normalised per spectrum, and interpolated onto the common axis.
Those are per-spectrum transforms and are not refitted by any condition; this matrix is the
input that goes *into* the scaling / centering / PCA step under audit.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0124/Database_fungi_2022.csv")
OUT = Path("/data/rba4/processed/N0124")
META_COLS = ["Sample", "Instru", "Strain", "Species", "Genus"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    head = pd.read_csv(RAW, nrows=0)
    cols = list(head.columns)
    assert cols[:5] == META_COLS, cols[:5]
    wn = np.array([float(c) for c in cols[5:]], dtype=np.float64)
    assert len(wn) == 960, len(wn)

    metas, blocks = [], []
    for chunk in pd.read_csv(RAW, chunksize=20000, dtype={c: str for c in META_COLS}):
        metas.append(chunk[META_COLS])
        blocks.append(chunk[cols[5:]].to_numpy(dtype=np.float32))
    meta = pd.concat(metas, ignore_index=True)
    X = np.vstack(blocks)
    assert X.shape == (len(meta), 960), (X.shape, len(meta))

    meta.to_csv(OUT / "meta.tsv", sep="\t", index=False)
    np.save(OUT / "X.npy", X)
    np.save(OUT / "wavenumbers.npy", wn)

    per_strain = meta.groupby("Strain").size()
    strain_species = meta.drop_duplicates("Strain").set_index("Strain")["Species"]
    per_species_strains = strain_species.value_counts().to_dict()
    both_instr = (
        meta.groupby("Strain")["Instru"].nunique().pipe(lambda s: int((s > 1).sum()))
    )
    rs = X.sum(1)
    chk = {
        "n_spectra": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "wavenumber_min": float(wn.min()),
        "wavenumber_max": float(wn.max()),
        "n_strains": int(meta["Strain"].nunique()),
        "n_species": int(meta["Species"].nunique()),
        "species_spectra": meta["Species"].value_counts().to_dict(),
        "strains_per_species": per_species_strains,
        "spectra_per_strain": {
            "min": int(per_strain.min()),
            "median": float(per_strain.median()),
            "max": int(per_strain.max()),
            "mean": float(per_strain.mean()),
            "n_below_1000": int((per_strain < 1000).sum()),
            "argmin": str(per_strain.idxmin()),
        },
        "instrument_spectra": meta["Instru"].value_counts().to_dict(),
        "strains_measured_on_both_instruments": both_instr,
        "row_sum": {"min": float(rs.min()), "max": float(rs.max()), "mean": float(rs.mean())},
    }
    (OUT / "prepare_check.json").write_text(json.dumps(chk, indent=1, sort_keys=True))
    print(json.dumps(chk, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
