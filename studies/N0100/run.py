"""N0100: the behavioural clock with the syllable scaling and the non-negative TCA moved inside the fold.

Conditions
  A0      the authors' own output: their released 45 age factors, their leave-one-fish-out scheme over all
          119 animals, sklearn RandomForestRegressor with default parameters.
  A_all   the same scheme and model on age factors this audit recomputed, with the scaling and the
          decomposition fitted on every animal and every day, as the paper did.
  A       A_all restricted to the animals that the paired conditions can afford (see FOLD_FISH).
  B       both fitted steps inside the fold: the min-max constants and the decomposition come from the 118
          training animals only, and the held-out animal's days get their loadings by non-negative least
          squares in those factors.
  C_scale / K_tca   only the scaling is moved inside the fold (the decomposition still sees every animal).
  C_tca   / K_scale only the decomposition is moved inside the fold (the scaling still sees every animal).
  With two fitted steps, C_<x> and K_<y> coincide; both names are written so the per-step table is complete.

Cost. One rank-45 non-negative decomposition of the 17747 x 144 x 100 tensor takes about 25 minutes of wall
time on this machine, so a decomposition cannot be refitted for each of 119 leave-one-fish-out folds. The
paired conditions therefore use leave-one-fish-out over a random subsample of FOLD_FISH animals: the training
set of every fold is still 118 animals, exactly as in the paper, and only the number of folds is reduced.
Decompositions are memoised on the pair (scaling constants, set of fitting rows), which is exact: 79 of the
119 animals do not change any syllable's dataset-wide maximum, so for those animals the scaling constants
fitted inside the fold equal the dataset-wide ones and the fit is shared.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed
from rba4 import evaluate, record, paired_ci
from pipeline import ScaleSyllables, NonNegCP, RANK

D = Path("/data/rba4/processed/N0100")
CACHE = D / "ncp_cache"
CACHE.mkdir(parents=True, exist_ok=True)
FOLD_FISH = int(os.environ.get("N0100_FOLD_FISH", 10))
SEEDS = range(int(os.environ.get("N0100_SEEDS", 2)))
N_JOBS = int(os.environ.get("N0100_JOBS", 5))
SUBSAMPLE_SEED = 20261231

# condition -> (scaling fitted on all rows?, decomposition fitted on all rows?)
CONDS = {"A": (True, True), "B": (False, False),
         "C_scale": (False, True), "K_tca": (False, True),
         "C_tca": (True, False), "K_scale": (True, False)}


def load():
    T = np.load(D / "tensor.npy")
    day = pd.read_csv(D / "fishdays.tsv", sep="\t")
    y = day["age_days"].to_numpy(float)
    fish = day["full_fish_name"].to_numpy()
    ids = np.array([f"{a}@{b}" for a, b in zip(fish, day["age_days"])])
    return T, day, y, fish, ids


def scale_params(T, rows):
    s = ScaleSyllables().fit(T[rows] if rows is not None else T)
    return s.min_, s.range_


def key_of(mn, rg, rows_mask):
    import hashlib
    h = hashlib.sha1()
    h.update(mn.tobytes()); h.update(rg.tobytes()); h.update(np.packbits(rows_mask).tobytes())
    return f"ncp_r{RANK}_{h.hexdigest()[:16]}"


def fit_ncp(T, mn, rg, rows_mask, key):
    """Fit the decomposition on the rows in rows_mask of the tensor scaled by (mn, rg); cache the factors."""
    f = CACHE / f"{key}.npz"
    if f.exists():
        return
    Z = (T[rows_mask].astype(np.float32) - mn) / rg
    t = time.time()
    m = NonNegCP(RANK, random_state=0).fit(Z)
    np.savez(f, time=m.factors_[1], syllable=m.factors_[2], obj=m.obj_, n_iter=m.n_iter_,
             n_rows=int(rows_mask.sum()), seconds=time.time() - t)
    print(f"  fitted {key}: rows={int(rows_mask.sum())} obj={m.obj_:.5f} iter={m.n_iter_} "
          f"{time.time() - t:.0f}s", flush=True)


def features(T, mn, rg, key):
    """Age factors of every fish-day in the factors stored under `key`, cached on disk.

    `key` is a hash of (mn, rg, fitting rows), so it identifies the scaling and the factors together."""
    fc = CACHE / f"{key}_feat.npy"
    z = np.load(CACHE / f"{key}.npz")
    if fc.exists():
        return np.load(fc), float(z["obj"])
    m = NonNegCP(RANK)
    m.factors_ = [None, z["time"], z["syllable"]]
    m.K_ = np.einsum("tr,sr->tsr", z["time"], z["syllable"]).reshape(144 * 100, RANK)
    out = np.empty((len(T), RANK))
    for i in range(0, len(T), 2000):
        sl = slice(i, min(i + 2000, len(T)))
        out[sl] = m.transform((T[sl].astype(np.float32) - mn) / rg)
    np.save(fc, out)
    return out, float(z["obj"])


def one_fold(F, y, tr, te, seed):
    e = RandomForestRegressor(random_state=seed).fit(F[tr], y[tr])
    return te, e.predict(F[te])


def run_folds(F, y, fish, held, seed, n_jobs=N_JOBS):
    """Leave-one-fish-out over the animals in `held`; the training set is always every other animal."""
    jobs = []
    for f in held:
        te = np.flatnonzero(fish == f)
        tr = np.flatnonzero(fish != f)
        jobs.append((tr, te))
    r = Parallel(n_jobs)(delayed(one_fold)(F, y, tr, te, seed) for tr, te in jobs)
    idx = np.concatenate([a[0] for a in r]); pred = np.concatenate([a[1] for a in r])
    fold = np.concatenate([[k] * len(a[0]) for k, a in enumerate(r)])
    return dict(index=idx, y=y[idx], score=pred, pred=pred, fold=fold, params=[{}] * len(r),
                selected=[None] * len(r), seed=seed)


def main():
    T, day, y, fish, ids = load()
    uf = np.unique(fish)
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    held = np.sort(rng.choice(uf, FOLD_FISH, replace=False))
    print("fish", len(uf), "fish-days", len(y), "held-out animals for the paired conditions:", list(held), flush=True)

    mn_all, rg_all = scale_params(T, None)
    all_mask = np.ones(len(y), bool)
    plan = {}                                     # (condition, fish) -> (mn, rg, key)
    for c, (scale_all, tca_all) in CONDS.items():
        for f in held:
            mn, rg = (mn_all, rg_all) if scale_all else scale_params(T, fish != f)
            mask = all_mask if tca_all else (fish != f)
            plan[(c, f)] = (mn, rg, key_of(mn, rg, mask), mask)
    ncp_jobs = {}
    for (mn, rg, k, mask) in plan.values():
        ncp_jobs.setdefault(k, (mn, rg, mask))
    ncp_jobs[key_of(mn_all, rg_all, all_mask)] = (mn_all, rg_all, all_mask)
    todo = [k for k in ncp_jobs if not (CACHE / f"{k}.npz").exists()]
    print(f"{len(ncp_jobs)} distinct decompositions, {len(todo)} still to fit", flush=True)
    if todo:
        Parallel(min(N_JOBS, len(todo)))(delayed(fit_ncp)(T, *ncp_jobs[k], k) for k in todo)

    runs, info = [], {}
    # --- A0: the authors' released age factors, their scheme, every one of the 119 animals held out once.
    F0 = np.load(D / "age_factors_published.npy")
    f0 = D / "A0_predictions.npz"
    if f0.exists():
        z = np.load(f0); r = dict(index=z["index"], y=z["y"], score=z["score"], pred=z["pred"], fold=z["fold"],
                                  params=[{}] * 119, selected=[None] * 119, seed=0)
    else:
        r = run_folds(F0, y, fish, uf, 0, n_jobs=N_JOBS + 1)
        np.savez(f0, **{k: r[k] for k in ("index", "y", "score", "pred", "fold")})
    r.update(condition="A0"); runs.append(r)
    info["A0"] = evaluate(r["y"], r["score"], r["pred"], "regression")
    # the same A0 predictions restricted to the animals the paired conditions use, so that the reimplemented
    # pipeline (A) and the authors' own output (A0) can be compared on exactly the same fish-days
    sub = np.isin(fish[r["index"]], held)
    info["A0_on_paired_animals"] = evaluate(r["y"][sub], r["score"][sub], r["pred"][sub], "regression")
    info["median_absolute_error_by_age_A0"] = float(np.median(
        pd.Series(np.abs(r["pred"] - r["y"]), index=y[r["index"]]).groupby(level=0).median()))
    print("A0", {k: round(v, 4) for k, v in info["A0"].items()}, flush=True)
    kA = key_of(mn_all, rg_all, all_mask)
    info["reconstruction_error_all_animals"] = float(np.load(CACHE / f"{kA}.npz")["obj"])

    # --- the paired conditions on the subsample.  C_scale/K_tca and C_tca/K_scale are the same run under two
    #     names (with two fitted steps, correcting one equals leaking only the other), so each is computed once.
    distinct = {}
    for c in CONDS:
        distinct.setdefault(CONDS[c], []).append(c)
    cache = {}
    for names in distinct.values():
        c = names[0]
        for f in held:
            mn, rg, k, _ = plan[(c, f)]
            if k not in cache:
                cache[k] = features(T, mn, rg, k)[0]
    jobs = [(names[0], f, seed) for names in distinct.values() for seed in SEEDS for f in held]
    out = Parallel(N_JOBS)(delayed(one_fold)(cache[plan[(c, f)][2]], y,
                                             np.flatnonzero(fish != f), np.flatnonzero(fish == f), seed)
                           for c, f, seed in jobs)
    byrun = {}
    for (c, f, seed), (te, p) in zip(jobs, out):
        byrun.setdefault((c, seed), []).append((te, p))
    for names in distinct.values():
        for seed in SEEDS:
            parts = byrun[(names[0], seed)]
            idx = np.concatenate([a[0] for a in parts]); pred = np.concatenate([a[1] for a in parts])
            fold = np.concatenate([[j] * len(a[0]) for j, a in enumerate(parts)])
            for c in names:
                runs.append(dict(index=idx, y=y[idx], score=pred, pred=pred, fold=fold,
                                 params=[{}] * len(parts), selected=[None] * len(parts),
                                 condition=c, seed=seed))
            if seed == 0:
                print("/".join(names), {k: round(v, 4) for k, v in
                                        evaluate(y[idx], pred, pred, "regression").items()}, flush=True)

    record("N0100", runs, "regression", dataset="zenodo.17238217 (males, ad libitum)",
           model="RandomForestRegressor on 45 TCA age factors", ids=ids)
    for m in ("pearson", "medae", "mae", "rmse", "r2"):
        info.setdefault("ci_A_vs_B", {})[m] = list(map(float, paired_ci(runs, m, "regression")))
    info["held_out_animals"] = list(map(str, held))
    info["n_fish_days_paired"] = int((np.isin(fish, held)).sum())
    info["decompositions"] = {k: {kk: float(np.asarray(v)) for kk, v in np.load(CACHE / f"{k}.npz").items()
                                  if kk in ("obj", "n_iter", "n_rows", "seconds")} for k in ncp_jobs}
    info["per_condition_subsample"] = {
        c: {m: float(np.mean([evaluate(r["y"], r["score"], r["pred"], "regression")[m]
                              for r in runs if r["condition"] == c]))
            for m in ("pearson", "medae", "mae", "r2")} for c in list(CONDS) }
    (ROOT / "studies/N0100/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "decompositions"}, indent=1))


if __name__ == "__main__":
    main()
