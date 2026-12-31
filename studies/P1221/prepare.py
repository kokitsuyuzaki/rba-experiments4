"""P1221: import the 39 wine chromatograms, segment the reference chromatogram, build the per-segment tensors.

Import and segmentation follow the released notebook (wine_dataset.ipynb, cells 10, 17, 26, 28) and its helper
libs/gcms_data_import.py: unit-mass binning of the netCDF scans, no baseline correction and no alignment for this
dataset, minima of the summed total ion current located with the released peakdetect at lookahead 15 and a delta of
the mean per-sample root-mean-square intensity.
"""
import sys, re
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
SRC = Path("/data/rba4/src/P1221"); OUT = Path("/data/rba4/processed/P1221"); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/data/rba4/processed/P1221")   # released peakdetect with one import path updated (patches/P1221)
from peakdetect import peakdetect

def read_cdf(p):
    d = netcdf_file(str(p), mmap=False)
    mv, si, iv, rt = (d.variables[k][:] for k in ("mass_values", "scan_index", "intensity_values", "scan_acquisition_time"))
    lo, hi = int(round(mv.min())), int(round(mv.max()))
    chrom = np.zeros((hi - lo + 1, si.shape[0]), dtype=np.int64)
    for i in range(si.shape[0] - 1):
        m = np.rint(mv[si[i]:si[i + 1]]).astype(int) - lo
        np.add.at(chrom[:, i], m, iv[si[i]:si[i + 1]])
    return chrom, np.asarray(rt), np.arange(lo, hi + 1)

def main():
    files = sorted((SRC / "chroms2").glob("*.CDF"))
    assert len(files) == 39, len(files)
    xs, rts, mzs = zip(*(read_cdf(p) for p in files))
    # The files cover m/z 35 to 346, 347 or 348; the released code assumes one common range. The three highest
    # masses are dropped here and the fraction of total intensity they carry is reported.
    lo = max(m[0] for m in mzs); hi = min(m[-1] for m in mzs)
    drop = sum(x[(m > hi), :].sum() for x, m in zip(xs, mzs)) / sum(x.sum() for x in xs)
    xs = [x[(m >= lo) & (m <= hi), :] for x, m in zip(xs, mzs)]
    assert len({x.shape for x in xs}) == 1, {x.shape for x in xs}
    l = int(np.floor(xs[0].shape[1] / 10) * 10)                      # the released code cuts to the next lower ten
    ar3d = np.stack([x[:, :l] for x in xs], axis=2).astype(float)
    print(f"m/z {lo}-{hi}; intensity above {hi} dropped: {drop:.2e}")
    rt = rts[int(np.argmax([len(r) for r in rts]))][:l]
    names = [p.name for p in files]
    cls = np.array([re.search(r"_(clos|rbs|vrb)_", n)[1] for n in names])
    tic = ar3d.sum(0)                                                 # scans x samples
    meantic = tic.sum(1)
    rms = np.mean([np.sqrt(np.sum(ar3d[:, :, s] ** 2) / ar3d.shape[1]) for s in range(ar3d.shape[2])])
    minima = peakdetect(meantic, lookahead=15, delta=np.median(rms))[1]
    cuts = np.concatenate([[0], [m[0] for m in minima], [len(meantic)]]).astype(int)
    print(f"samples {ar3d.shape[2]}, masses {ar3d.shape[0]}, scans {ar3d.shape[1]}, segments {len(cuts) - 1}, "
          f"classes {dict(zip(*np.unique(cls, return_counts=True)))}")
    np.savez_compressed(OUT / "wine.npz", cuts=cuts, classes=cls, names=names, rt=rt, mz=np.arange(lo, hi + 1), tic=tic)
    np.save(OUT / "ar3d.npy", ar3d.astype(np.float32))
main()
