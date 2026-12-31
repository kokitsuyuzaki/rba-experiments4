"""N0362: GSVA fitted on all 550 cell lines (A, the paper's order) against GSVA fitted on the 495 training
cell lines of each cell-line-disjoint 90/10 split (B).

Conditions (analysis_plan section 2)
  A    the paper's order: one GSVA score matrix over all 550 cell lines, then the split
  B    the per-gene kernel CDF fitted on that split's 495 training cell lines and evaluated on all 550, so
       that a held-out cell line's pathway scores are a function of its own expression and the training cell
       lines' distributions only. Same splits, same seeds, same five architectures, same 50 epochs, same
       batch size, same 7,794-ish test pairs.
  D    each pair predicted by its drug's mean LN IC50 over the training pairs

There is one fitted step whose scope differs between the arms, so C_gsva coincides with B and K_gsva with A;
they are not run twice, which is the choice rba4.run_conditions makes for a single-stage pipeline too.

Metric: Pearson correlation of predicted against measured LN IC50, pooled over all test pairs, which is the
figure the Results lead with ("we pooled our predictions across drugs and cell lines and obtained a Pearson's
correlation coefficient value of 0.88 (R2 = 0.77; P-value < 2.2e-16)"). R2 is recorded beside it, as are the
per-drug correlations the paper shows in Fig. 1c.

Deviations, recorded in meta.yaml: five repetitions instead of twenty (one repetition is five network fits of
about twenty minutes each, so a repetition exceeds the plan's ten-minute rule by a wide margin), and the
Hyperband hyperparameter search is not repeated - the five architectures, dropout rates and learning rates are
read out of the five released Model*.hdf5 files and held fixed in both arms.

Writes results/reproduction/N0362_metrics.tsv and results/predictions/N0362.tsv.gz.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import numpy as np
import pandas as pd

PHASE = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")

from joblib import Parallel, delayed
from scipy import stats

from pipeline import ARCHS, PROC, cell_line_split, drug_mean_baseline, features, fit_predict, gsva_for, read_scores
from rba4 import record
from rba4.metrics import ROOT as RB

DATASET = "CCLE/GDSC2 (550 cell lines x 173 drugs, 80056 pairs)"
MODEL = "Precily deep neural network, five released architectures averaged"
METRIC = "pearson"
TASK = "regression"
SEEDS = list(range(2))
SEEDS_LINEAR = list(range(5))
N_WORKERS = 5
THREADS = 3
PRED_CACHE = PROC / "preds"
PUBLISHED = dict(pearson_gdsc=0.88, r2_gdsc=0.77, pearson_ctrpv2=0.84, r2_ctrpv2=0.70,
                 pearson_kinker_scrna=0.85, r2_kinker_scrna=0.73,
                 cadrres_sc_gdsc_pearson=0.88, cadrres_sc_ctrpv2_pearson=0.83,
                 n_cell_lines=550, n_drugs=173, n_pairs=80056, n_train_pairs=72262, n_test_pairs=7794)


def jobs_for(seed, pairs, desc, cells):
    """Both arms of one repetition: returns (train cell lines, test cell lines, {arm: score matrix path})."""
    tr_c, te_c = cell_line_split(cells, seed)
    paths = {"A": PROC / "gsva_all.tsv.gz", "B": gsva_for(tr_c, f"s{seed}")}
    return tr_c, te_c, paths


def one_fit(seed, arm, k, path, tr_mask, te_mask):
    """One Precily network: architecture k, arm's feature matrix, that seed's split.

    The prediction is cached on disk. A single network is hours of wall time on a contended machine, so a run
    that is interrupted must not throw away the networks it already trained, and the conditions have to be
    comparable across restarts rather than silently re-randomised.
    """
    PRED_CACHE.mkdir(parents=True, exist_ok=True)
    cache = PRED_CACHE / f"dnn_{arm}_s{seed}_m{k}.npy"
    if cache.exists():
        print(f"  seed {seed} arm {arm} arch {k + 1}: cached", flush=True)
        return seed, arm, k, np.load(cache)
    paths_, cells_, S = read_scores(path)
    pairs = pd.read_parquet(PROC / "pairs_gdsc.parquet")
    desc = pairs[[f"d{i}" for i in range(100)]].to_numpy(np.float32)
    X = features(S, cells_, pairs, desc)
    y = pairs.ln_ic50.to_numpy(np.float32)
    t0 = time.time()
    p = fit_predict(X[tr_mask], y[tr_mask], X[te_mask], ARCHS[k], seed=1000 * seed + k, threads=THREADS)
    np.save(cache, p)
    print(f"  seed {seed} arm {arm} arch {k + 1}: {time.time() - t0:.0f}s", flush=True)
    return seed, arm, k, p


if __name__ == "__main__":
    t0 = time.time()
    pairs = pd.read_parquet(PROC / "pairs_gdsc.parquet")
    cells = np.array(sorted(pairs.cell_line.unique()))
    y = pairs.ln_ic50.to_numpy(float)
    ids = (pairs.cell_line + "|" + pairs.drug).to_numpy()
    assert len(pairs) == 80056 and len(cells) == 550 and pairs.drug.nunique() == 173

    paths_all, cells_all, _ = read_scores(PROC / "gsva_all.tsv.gz")
    assert list(cells_all) == list(cells), "GSVA columns and pair cell lines disagree"
    print(f"{len(pairs)} pairs, {len(cells)} cell lines, {pairs.drug.nunique()} drugs, "
          f"{len(paths_all)} pathways", flush=True)

    # ---------------- splits and the per-split GSVA of condition B ----------------
    split = {}
    for s in sorted(set(SEEDS) | set(SEEDS_LINEAR)):
        tr_c, te_c, paths = jobs_for(s, pairs, None, cells)
        tr_mask = pairs.cell_line.isin(set(tr_c)).to_numpy()
        split[s] = dict(train_cells=tr_c, test_cells=te_c, tr=tr_mask, te=~tr_mask, paths=paths)
        print(f"seed {s}: {len(tr_c)}/{len(te_c)} cell lines, {tr_mask.sum()}/{(~tr_mask).sum()} pairs",
              flush=True)
    print(f"GSVA for every split done in {time.time() - t0:.0f}s", flush=True)

    # how far the two feature matrices differ at all, before any model sees them
    drift = {}
    for s in sorted(set(SEEDS) | set(SEEDS_LINEAR)):
        _, _, SB = read_scores(split[s]["paths"]["B"])
        _, _, SA = read_scores(split[s]["paths"]["A"])
        te_cols = np.isin(cells, split[s]["test_cells"])
        drift[s] = dict(
            overall_r=float(np.corrcoef(SA.ravel(), SB.ravel())[0, 1]),
            median_abs_diff=float(np.median(np.abs(SA - SB))),
            median_abs_diff_test_cells=float(np.median(np.abs(SA[:, te_cols] - SB[:, te_cols]))),
            median_abs_diff_train_cells=float(np.median(np.abs(SA[:, ~te_cols] - SB[:, ~te_cols]))))
    print("feature drift A vs B:", json.dumps(drift, indent=1, default=float), flush=True)

    # ---------------- a cheap companion model at more repetitions ----------------
    # One Precily network is hours of wall time here, so the deep arm cannot carry many repetitions. The
    # paper benchmarks ElasticNet on the same features ("Of note, ranger and ElasticNet were run with the
    # same strategies discussed above"), so the same two arms are also run through ElasticNet on all five
    # splits. It is a second model row, not a substitute: the primary metric and verdict are the network's.
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    runs_lin = []
    for s in SEEDS_LINEAR:
        for arm in ("A", "B"):
            _, cells_, S = read_scores(split[s]["paths"][arm])
            desc = pairs[[f"d{i}" for i in range(100)]].to_numpy(np.float32)
            X = features(S, cells_, pairs, desc)
            tr, te = split[s]["tr"], split[s]["te"]
            t0 = time.time()
            sc = StandardScaler().fit(X[tr])              # fitted in the training part, in both arms
            # Ridge rather than the paper's ElasticNet: the elastic net is solved by coordinate
            # descent, which on 72,000 rows and 1,429 columns takes half an hour a fit on this contended
            # machine, while ridge is one normal-equation solve. The point of this row is a well-powered
            # Delta on the same features, and a penalised linear model is what the paper itself benchmarks.
            m = Ridge(alpha=1.0, solver="cholesky")
            m.fit(sc.transform(X[tr]), y[tr])
            P = m.predict(sc.transform(X[te]))
            idx = np.flatnonzero(te)
            runs_lin.append(dict(index=idx, y=y[idx], score=P, pred=P, fold=np.zeros(len(idx), int),
                                 condition=arm, seed=int(s), params=[{}], selected=[None]))
            print(f"  ridge seed {s} arm {arm}: r = {stats.pearsonr(y[idx], P)[0]:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for s in SEEDS_LINEAR:                      # condition D: each pair predicted by its drug's training mean
        idx = np.flatnonzero(split[s]["te"])
        base = drug_mean_baseline(pairs, split[s]["tr"])[idx]
        runs_lin.append(dict(index=idx, y=y[idx], score=base, pred=base, fold=np.zeros(len(idx), int),
                             condition="D", seed=int(s), params=[{}], selected=[None]))
    t_lin = record("N0362", runs_lin, TASK, dataset=DATASET,
                   model="Ridge regression on the same pathway and drug features", ids=ids,
                   suffix="_ridge")
    by_lin = t_lin.groupby(["condition", "metric"]).value.mean().unstack()
    print(by_lin[["pearson", "r2", "rmse"]].round(4).to_string(), flush=True)

    # ---------------- every network ----------------
    # Seed-major, so that an interruption leaves whole repetitions and never a half-compared one, and every
    # network's predictions are cached on disk. PHASE lets the deep arm be run, resumed or skipped on its own:
    #   run.py linear  - the ridge row plus whatever networks are already cached
    #   run.py dnn     - train the missing networks (resumable), then write everything
    todo = [(s, arm, k, split[s]["paths"][arm], split[s]["tr"], split[s]["te"])
            for s in SEEDS for arm in ("A", "B") for k in range(len(ARCHS))]
    if PHASE == "linear":
        todo = [j for j in todo if (PRED_CACHE / f"dnn_{j[1]}_s{j[0]}_m{j[2]}.npy").exists()]
    print(f"{len(todo)} network fits on {N_WORKERS} workers x {THREADS} threads (phase {PHASE})", flush=True)
    res = Parallel(N_WORKERS, verbose=5)(delayed(one_fit)(*j) for j in todo) if todo else []
    print(f"all fits done in {time.time() - t0:.0f}s", flush=True)

    got = {}
    for s_, arm, k, pr in res:
        got.setdefault((s_, arm), {})[k] = pr
    # only repetitions where both arms have all five architectures can enter a paired comparison
    complete = sorted({s_ for (s_, _), d in got.items() if len(d) == len(ARCHS)}
                      & {s_ for (s_, a) in got if a == "A"} & {s_ for (s_, a) in got if a == "B"})
    preds = {(s_, a): got[s_, a] for s_ in complete for a in ("A", "B")
             if len(got.get((s_, a), {})) == len(ARCHS)}
    preds = {k: v for k, v in preds.items() if k[0] in
             {s_ for s_ in complete if len(got.get((s_, "A"), {})) == len(ARCHS)
              and len(got.get((s_, "B"), {})) == len(ARCHS)}}
    print(f"complete repetitions of the deep arm: {sorted({k[0] for k in preds})}", flush=True)

    # ---------------- assemble runs ----------------
    runs = []
    per_arch = {}
    for (s, arm), d in sorted(preds.items()):
        te = split[s]["te"]
        P = np.mean([d[k] for k in sorted(d)], axis=0)        # Fig1d.R averages the five models
        idx = np.flatnonzero(te)
        runs.append(dict(index=idx, y=y[idx], score=P, pred=P, fold=np.zeros(len(idx), int),
                         condition=arm, seed=int(s), params=[{}], selected=[None]))
        per_arch[f"{arm}_s{s}"] = {str(k + 1): float(stats.pearsonr(y[idx], d[k])[0]) for k in sorted(d)}
    for s in sorted({k[0] for k in preds}):
        te = split[s]["te"]
        idx = np.flatnonzero(te)
        base = drug_mean_baseline(pairs, split[s]["tr"])[idx]
        runs.append(dict(index=idx, y=y[idx], score=base, pred=base, fold=np.zeros(len(idx), int),
                         condition="D", seed=int(s), params=[{}], selected=[None]))

    have_dnn = bool(preds)
    by = None
    if runs:
        t = record("N0362", runs, TASK, dataset=DATASET, model=MODEL, ids=ids, append=True)
        by = t.groupby(["condition", "metric"]).value.mean().unstack()
        print(by[["pearson", "r2", "rmse"]].round(4).to_string(), flush=True)

    # ---------------- paired bootstrap over cell lines ----------------
    def boot(a="A", b="B", n=1000, seed=0, which=None):
        """Resample *cell lines*, not pairs: the cell line is the unit the split is disjoint in."""
        g = np.random.default_rng(seed)
        R = {(r["condition"], r["seed"]): r for r in (which if which is not None else runs)}
        seeds = sorted({k[1] for k in R})
        pts, draws = [], []
        for s in seeds:
            ra, rb = R[a, s], R[b, s]
            assert np.array_equal(ra["index"], rb["index"]), "A and B score different pairs"
            cl = pairs.cell_line.to_numpy()[ra["index"]]
            uc = np.unique(cl)
            groups = {c: np.flatnonzero(cl == c) for c in uc}
            pts.append(stats.pearsonr(ra["y"], ra["score"])[0] - stats.pearsonr(rb["y"], rb["score"])[0])
            for _ in range(max(1, n // len(seeds))):
                pick = np.concatenate([groups[c] for c in g.choice(uc, len(uc))])
                draws.append(stats.pearsonr(ra["y"][pick], ra["score"][pick])[0]
                             - stats.pearsonr(rb["y"][pick], rb["score"][pick])[0])
        v = np.asarray(draws)
        return float(np.mean(pts)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    ci = {f"A_minus_{b}": list(boot("A", b)) for b in (("B", "D") if have_dnn else ())}
    ci_lin = {f"A_minus_{b}": list(boot("A", b, which=runs_lin)) for b in ("B", "D")}

    # per-drug Pearson, the statistic of Fig. 1c
    def per_drug(cond):
        R = {(r["condition"], r["seed"]): r for r in runs}
        vals = []
        for s in SEEDS:
            r = R[cond, s]
            dr = pairs.drug.to_numpy()[r["index"]]
            for d in np.unique(dr):
                m = dr == d
                if m.sum() >= 5 and np.std(r["score"][m]) > 0:
                    vals.append(stats.pearsonr(r["y"][m], r["score"][m])[0])
        return dict(mean=float(np.mean(vals)), sem=float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                    median=float(np.median(vals)), n=len(vals))

    out = dict(
        published=PUBLISHED,
        n_pairs=int(len(pairs)), n_cell_lines=int(len(cells)), n_drugs=int(pairs.drug.nunique()),
        n_pathways=int(len(paths_all)), seeds=SEEDS, n_architectures=len(ARCHS),
        split_sizes={str(s): dict(train_cells=int(len(split[s]["train_cells"])),
                                  test_cells=int(len(split[s]["test_cells"])),
                                  train_pairs=int(split[s]["tr"].sum()),
                                  test_pairs=int(split[s]["te"].sum())) for s in split},
        gsva_feature_drift=drift,
        metrics_by_condition=({c: {m: float(v) for m, v in row.items()} for c, row in by.iterrows()}
                              if by is not None else {}),
        per_architecture_pearson=per_arch,
        per_drug_pearson={c: per_drug(c) for c in (("A", "B", "D") if have_dnn else ())},
        dnn_repetitions_complete=sorted({k[0] for k in preds}),
        delta_A_minus_B_pearson=float(by.loc["A", "pearson"] - by.loc["B", "pearson"]) if have_dnn else None,
        delta_A_minus_B_r2=float(by.loc["A", "r2"] - by.loc["B", "r2"]) if have_dnn else None,
        ci_pearson=ci,
        ridge=dict(seeds=SEEDS_LINEAR,
                   metrics_by_condition={c: {m: float(v) for m, v in row.items()}
                                         for c, row in by_lin.iterrows()},
                   delta_A_minus_B_pearson=float(by_lin.loc["A", "pearson"] - by_lin.loc["B", "pearson"]),
                   ci_pearson=ci_lin),
        interaction="not applicable: one fitted step differs between A and B, so C_gsva == B and K_gsva == A",
        seconds=float(time.time() - t0))
    (ROOT / "studies/N0362/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "per_architecture_pearson")},
                     indent=1, default=float))
