"""N0119 helpers around rma.R: the array-major -> probe-major transpose, and the RMA out-of-sample
extension that places a held-out array in a summarisation fitted on the training arrays only.

usage:
  python transpose.py group                 write group_r.bin (1-based probe-set code per probe)
  python transpose.py t <all|train>         pm_qn_<nm>.f32 (arrays x probes) -> pm_qn_<nm>_probe.f32
  python transpose.py extend <all|train>    fit_<nm>.f32 -> expr_<nm>.npy for all 735 arrays
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("/data/rba4/processed/N0119")
NP = 3579193
S = pd.read_csv(OUT / "samples.csv")
NAR = len(S)
SETS = {"all": np.arange(NAR), "train": np.flatnonzero(S.train.values == 1)}


def group_file():
    g = np.load(OUT / "pm_group.npy").astype(np.int32) + 1
    assert np.all(np.diff(g) >= 0), "probes must be sorted by probe set"
    g.tofile(OUT / "group_r.bin")
    print("group_r.bin:", g.min(), g.max(), len(g))


def transpose(nm, block=120_000):
    src = np.memmap(OUT / f"pm_qn_{nm}.f32", np.float32, "r", shape=(NAR, NP))
    dst = np.memmap(OUT / f"pm_qn_{nm}_probe.f32", np.float32, "w+", shape=(NP, NAR))
    for s in range(0, NP, block):
        e = min(s + block, NP)
        dst[s:e] = np.ascontiguousarray(src[:, s:e].T)
        print(f"  transpose {nm} {e}/{NP}", flush=True)
    dst.flush()


def extend(nm):
    """Chip effects for every array from probe affinities fixed on the fitting arrays."""
    g = np.load(OUT / "pm_group.npy")
    ng = int(g.max()) + 1
    fitj = SETS[nm]
    fit = np.fromfile(OUT / f"fit_{nm}.f32", np.float32).reshape(ng, len(fitj), order="F")
    if len(fitj) == NAR:
        np.save(OUT / f"expr_{nm}.npy", fit.astype(np.float32))
        print(f"expr_{nm}.npy = fit (nothing to extend)", fit.shape)
        return
    rest = np.setdiff1d(np.arange(NAR), fitj)
    Y = np.memmap(OUT / f"pm_qn_{nm}_probe.f32", np.float32, "r", shape=(NP, NAR))
    bounds = np.searchsorted(g, np.arange(ng + 1))
    res = np.empty((ng, NAR), np.float32)
    res[:, fitj] = fit
    step = 400
    for g0 in range(0, ng, step):
        g1 = min(g0 + step, ng)
        a, b = bounds[g0], bounds[g1]
        blk = np.asarray(Y[a:b], np.float32)
        for k in range(g1 - g0):
            ii = slice(bounds[g0 + k] - a, bounds[g0 + k + 1] - a)
            p = blk[ii]
            # probe affinities held fixed at the fitting arrays' median residual, then one polish step
            # for the held-out arrays: the single-pass out-of-sample extension frozen RMA uses
            aff = np.median(p[:, fitj] - fit[g0 + k][None, :], axis=1)
            res[g0 + k, rest] = np.median(p[:, rest] - aff[:, None], axis=0)
        print(f"  extend {nm} {g1}/{ng}", flush=True)
    np.save(OUT / f"expr_{nm}.npy", res)
    print(f"expr_{nm}.npy written", res.shape)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "group":
        group_file()
    elif cmd == "t":
        transpose(sys.argv[2])
    elif cmd == "extend":
        extend(sys.argv[2])
    else:
        raise SystemExit(__doc__)
