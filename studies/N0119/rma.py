"""N0119: everything in RMA after the per-array background correction (which is rma.R).

  target              the quantile reference of each fitting set: the mean sorted background-corrected
                      intensity over the arrays of that set. Two sets: all 735 arrays (the order the
                      organisers used) and the 367 training arrays (the corrected order).
  qn <w> <n>          every array mapped onto each reference by its average ranks, then log2. Held-out
                      arrays are mapped against the stored reference, which is the frozen-RMA
                      out-of-sample extension of the normalisation step. Both references are done in one
                      pass, because the ranks that dominate the cost are the same for both. Arrays are
                      dealt round robin to `n` workers, each writing only its own arrays' slots.
  mp <all|train> <w> <n>
                      Tukey median polish per probe set over the arrays of the fitting set, giving the
                      chip effects; then the probe affinities are held fixed and one polish step places
                      every held-out array in the same summarisation. The probe sets are split into `n`
                      contiguous ranges of equal probe count, one per worker, each writing its own part.
  join <all|train> <n>
                      concatenate the parts into expr_<nm>.npy, genes x 735.

Why not preprocessCore: every C routine of the installed preprocessCore 1.72.0 aborts with
"return code from pthread_create() is 22" in this environment, so normalize.quantiles.use.target and
subColSummarizeMedianpolish are unavailable and are implemented here instead. The median polish follows
R's `medpolish`: alternate row and column medians, ten iterations, the row and column effects recentred
on their own medians into the overall term.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

OUT = Path("/data/rba4/processed/N0119")
NP = 3579193
ITERS = 10
S = pd.read_csv(OUT / "samples.csv")
NAR = len(S)
SETS = {"all": np.arange(NAR), "train": np.flatnonzero(S.train.values == 1)}


def _bg(i):
    """One array's background-corrected PM intensities, as rma.R wrote them."""
    v = np.fromfile(OUT / "bg" / f"{S.gsm.iloc[i]}.f32", np.float32)
    assert len(v) == NP and v.max() > 0, (i, S.gsm.iloc[i], len(v))
    return v.astype(np.float64)


def targets():
    acc = {k: np.zeros(NP) for k in SETS}
    member = {k: np.zeros(NAR, bool) for k in SETS}
    for k, j in SETS.items():
        member[k][j] = True
    for i in range(NAR):
        v = np.sort(_bg(i))
        for k in SETS:
            if member[k][i]:
                acc[k] += v
        if i % 50 == 0:
            print(f"  target {i}/{NAR}", flush=True)
    for k, j in SETS.items():
        (acc[k] / len(j)).astype(np.float32).tofile(OUT / f"target_{k}.f32")
        print(f"target_{k}.f32 written")


def _map(r, ref):
    """Interpolate average ranks into a reference distribution. The reference x-coordinates are exactly
    the integers 1..NP, so this is direct indexing; np.interp would binary-search every one of the 3.6
    million points and takes about ten seconds an array on this machine."""
    f = np.floor(r)
    i = f.astype(np.int64) - 1
    np.clip(i, 0, len(ref) - 1, out=i)
    j = np.minimum(i + 1, len(ref) - 1)
    d = r - f
    return ref[i] * (1.0 - d) + ref[j] * d


def alloc():
    for nm in SETS:
        f = OUT / f"pm_qn_{nm}.f32"
        if not f.exists() or f.stat().st_size != 4 * NAR * NP:
            np.memmap(f, np.float32, "w+", shape=(NAR, NP)).flush()
        print(f"pm_qn_{nm}.f32 allocated")


def qn(w, nw):
    ref = {nm: np.fromfile(OUT / f"target_{nm}.f32", np.float32).astype(np.float64) for nm in SETS}
    assert all(len(v) == NP for v in ref.values())
    dst = {nm: np.memmap(OUT / f"pm_qn_{nm}.f32", np.float32, "r+", shape=(NAR, NP)) for nm in SETS}
    mine = range(w - 1, NAR, nw)
    for n, i in enumerate(mine):
        # average ranks over ties, as normalize.quantiles does, then interpolate into each reference
        r = rankdata(_bg(i), method="average")
        for nm in SETS:
            dst[nm][i] = np.log2(np.maximum(_map(r, ref[nm]), 1e-6)).astype(np.float32)
        if n % 10 == 0:
            print(f"  qn worker {w}: {n}/{len(mine)}", flush=True)
    for v in dst.values():
        v.flush()
    (OUT / f"qn_done_{w}.txt").write_text(f"{len(mine)}\n")
    print(f"qn worker {w} done ({len(mine)} arrays)")


def medpolish(X, iters=ITERS):
    """R's medpolish. Returns (overall + column effects), the RMA chip effects on the log2 scale."""
    z = X.astype(np.float64, copy=True)
    r = np.zeros(z.shape[0]); c = np.zeros(z.shape[1]); t = 0.0
    for _ in range(iters):
        d = np.median(z, axis=1); z -= d[:, None]; r += d
        m = np.median(c); c -= m; t += m
        d = np.median(z, axis=0); z -= d[None, :]; c += d
        m = np.median(r); r -= m; t += m
    return t + c, r


def _ranges(bounds, ng, nw):
    """Contiguous probe-set ranges holding about the same number of probes each."""
    edges = [int(np.searchsorted(bounds, round(k * bounds[ng] / nw))) for k in range(nw + 1)]
    edges[0], edges[-1] = 0, ng
    for k in range(1, nw):
        edges[k] = min(max(edges[k], edges[k - 1]), ng)
    return list(zip(edges[:-1], edges[1:]))


def mp(nm, w=1, nw=1, step=200):
    g = np.load(OUT / "pm_group.npy")
    ng = int(g.max()) + 1
    fitj = SETS[nm]
    rest = np.setdiff1d(np.arange(NAR), fitj)
    bounds = np.searchsorted(g, np.arange(ng + 1))
    lo, hi = _ranges(bounds, ng, nw)[w - 1]
    # read straight from the array-major file: one block of probe sets is a contiguous slice of every
    # array, so no separate probe-major copy of the 10.5 GB matrix is needed
    Y = np.memmap(OUT / f"pm_qn_{nm}.f32", np.float32, "r", shape=(NAR, NP))
    res = np.empty((hi - lo, NAR), np.float32)
    for g0 in range(lo, hi, step):
        g1 = min(g0 + step, hi)
        blk = np.array(Y[:, bounds[g0]:bounds[g1]].T, np.float32, order="C")   # probes x arrays
        off = bounds[g0]
        for k in range(g1 - g0):
            p = blk[bounds[g0 + k] - off: bounds[g0 + k + 1] - off]
            chip, aff = medpolish(p[:, fitj])
            res[g0 + k - lo, fitj] = chip
            if len(rest):
                res[g0 + k - lo, rest] = np.median(p[:, rest] - aff[:, None], axis=0)
        if (g0 - lo) % (step * 10) == 0:
            print(f"  mp {nm} worker {w}: {g1 - lo}/{hi - lo}", flush=True)
    np.save(OUT / f"mp_part_{nm}_{w}.npy", res)
    print(f"mp_part_{nm}_{w}.npy written {res.shape} (probe sets {lo}..{hi})")


def join(nm, nw):
    g = np.load(OUT / "pm_group.npy")
    ng = int(g.max()) + 1
    parts = [np.load(OUT / f"mp_part_{nm}_{w}.npy") for w in range(1, nw + 1)]
    E = np.concatenate(parts, axis=0)
    assert E.shape == (ng, NAR), E.shape
    assert np.isfinite(E).all(), "the summarisation left non-finite values"
    np.save(OUT / f"expr_{nm}.npy", E)
    for w in range(1, nw + 1):
        (OUT / f"mp_part_{nm}_{w}.npy").unlink()
    print(f"expr_{nm}.npy written {E.shape}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "target":
        targets()
    elif cmd == "alloc":
        alloc()
    elif cmd == "qn":
        qn(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "mp":
        mp(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "join":
        join(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
