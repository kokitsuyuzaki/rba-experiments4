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
SEEDS = list(range(5))
N_WORKERS = 4
THREADS = 2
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
    """One Precily network: architecture k, arm's feature matrix, that seed's split."""
    paths_, cells_, S = read_scores(path)
    pairs = pd.read_parquet(PROC / "pairs_gdsc.parquet")
    desc = pairs[[f"d{i}" for i in range(100)]].to_numpy(np.float32)
    X = features(S, cells_, pairs, desc)
    y = pairs.ln_ic50.to_numpy(np.float32)
    t0 = time.time()
    p = fit_predict(X[tr_mask], y[tr_mask], X[te_mask], ARCHS[k], seed=1000 * seed + k, threads=THREADS)
    print(f"  seed {seed} arm {arm} arch {k + 1}: {time.time() - t0:.0f}s", flush=True)
    return seed, arm, k, p


if __name__ == "__main__":
    t0 = time.time()
    pairs = pd.read_parquet(PROC / "pairs_gdsc.parquet")
    cells = np.array(sorted(pairs.cell_line.unique()))
    y = pairs.ln_ic50.to_numpy(float)
    assert len(pairs) == 80056 and len(cells) == 550 and pairs.drug.nunique() == 173

    paths_all, cells_all, _ = read_scores(PROC / "gsva_all.tsv.gz")
    assert list(cells_all) == list(cells), "GSVA columns and pair cell lines disagree"
    print(f"{len(pairs)} pairs, {len(cells)} cell lines, {pairs.drug.nunique()} drugs, "
          f"{len(paths_all)} pathways", flush=True)

    # ---------------- splits and the per-split GSVA of condition B ----------------
    split = {}
    for s in SEEDS:
        tr_c, te_c, paths = jobs_for(s, pairs, None, cells)
        tr_mask = pairs.cell_line.isin(set(tr_c)).to_numpy()
        split[s] = dict(train_cells=tr_c, test_cells=te_c, tr=tr_mask, te=~tr_mask, paths=paths)
        print(f"seed {s}: {len(tr_c)}/{len(te_c)} cell lines, {tr_mask.sum()}/{(~tr_mask).sum()} pairs",
              flush=True)
    print(f"GSVA for every split done in {time.time() - t0:.0f}s", flush=True)

    # how far the two feature matrices differ at all, before any model sees them
    drift = {}
    for s in SEEDS:
        _, _, SB = read_scores(split[s]["paths"]["B"])
        _, _, SA = read_scores(split[s]["paths"]["A"])
        te_cols = np.isin(cells, split[s]["test_cells"])
        drift[s] = dict(
            overall_r=float(np.corrcoef(SA.ravel(), SB.ravel())[0, 1]),
            median_abs_diff=float(np.median(np.abs(SA - SB))),
            median_abs_diff_test_cells=float(np.median(np.abs(SA[:, te_cols] - SB[:, te_cols]))),
            median_abs_diff_train_cells=float(np.median(np.abs(SA[:, ~te_cols] - SB[:, ~te_cols]))))
    print("feature drift A vs B:", json.dumps(drift, indent=1, default=float), flush=True)

    # ---------------- every network ----------------
    todo = [(s, arm, k, split[s]["paths"][arm], split[s]["tr"], split[s]["te"])
            for s in SEEDS for arm in ("A", "B") for k in range(len(ARCHS))]
    print(f"{len(todo)} network fits on {N_WORKERS} workers x {THREADS} threads", flush=True)
    res = Parallel(N_WORKERS, verbose=5)(delayed(one_fit)(*j) for j in todo)
    print(f"all fits done in {time.time() - t0:.0f}s", flush=True)

    preds = {}
    for s, arm, k, p in res:
        preds.setdefault((s, arm), {})[k] = p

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
    for s in SEEDS:
        te = split[s]["te"]
        idx = np.flatnonzero(te)
        base = drug_mean_baseline(pairs, split[s]["tr"])[idx]
        runs.append(dict(index=idx, y=y[idx], score=base, pred=base, fold=np.zeros(len(idx), int),
                         condition="D", seed=int(s), params=[{}], selected=[None]))

    ids = (pairs.cell_line + "|" + pairs.drug).to_numpy()
    t = record("N0362", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)
    by = t.groupby(["condition", "metric"]).value.mean().unstack()
    print(by[["pearson", "r2", "rmse"]].round(4).to_string(), flush=True)

    # ---------------- paired bootstrap over cell lines ----------------
    def boot(a="A", b="B", n=1000, seed=0):
        """Resample *cell lines*, not pairs: the cell line is the unit the split is disjoint in."""
        g = np.random.default_rng(seed)
        R = {(r["condition"], r["seed"]): r for r in runs}
        pts, draws = [], []
        for s in SEEDS:
            ra, rb = R[a, s], R[b, s]
            assert np.array_equal(ra["index"], rb["index"]), "A and B score different pairs"
            cl = pairs.cell_line.to_numpy()[ra["index"]]
            uc = np.unique(cl)
            groups = {c: np.flatnonzero(cl == c) for c in uc}
            pts.append(stats.pearsonr(ra["y"], ra["score"])[0] - stats.pearsonr(rb["y"], rb["score"])[0])
            for _ in range(n // len(SEEDS)):
                pick = np.concatenate([groups[c] for c in g.choice(uc, len(uc))])
                draws.append(stats.pearsonr(ra["y"][pick], ra["score"][pick])[0]
                             - stats.pearsonr(rb["y"][pick], rb["score"][pick])[0])
        v = np.asarray(draws)
        return float(np.mean(pts)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    ci = {f"A_minus_{b}": list(boot("A", b)) for b in ("B", "D")}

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
                                  test_pairs=int(split[s]["te"].sum())) for s in SEEDS},
        gsva_feature_drift=drift,
        metrics_by_condition={c: {m: float(v) for m, v in row.items()} for c, row in by.iterrows()},
        per_architecture_pearson=per_arch,
        per_drug_pearson={c: per_drug(c) for c in ("A", "B", "D")},
        delta_A_minus_B_pearson=float(by.loc["A", "pearson"] - by.loc["B", "pearson"]),
        delta_A_minus_B_r2=float(by.loc["A", "r2"] - by.loc["B", "r2"]),
        ci_pearson=ci,
        interaction="not applicable: one fitted step differs between A and B, so C_gsva == B and K_gsva == A",
        seconds=float(time.time() - t0))
    (ROOT / "studies/N0362/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "per_architecture_pearson")},
                     indent=1, default=float))
