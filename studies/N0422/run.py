"""N0422: the SVD rank chosen on the reported held-out block (A, the paper's order) against the same rank
chosen by an inner bi-cross-validation inside the training submatrix (B).

Conditions (analysis_plan section 2)
  A0        the paper's own procedure at the released notebook's own seed (85281), 100 iterations of 100
            random training mutants, rank by lowest MSE against the reported block. Reported under both
            aggregations: by barcode, as the Methods text describes, and by barcode x selected rank, as the
            released notebook's groupby does.
  A         the same procedure over 20 independent seeds, each 100 iterations
  B         the rank chosen by an inner bi-cross-validation inside submatrix D alone (3 of the 8 training
            environments and half the 100 training mutants held out, 20 inner splits), everything else
            identical: the same seeds, the same training-mutant draws, the same estimator, the same
            prediction averaging and the same 774 x 4 evaluated entries
  B_prop    the same, but with the inner split holding out 87% of the training mutants, the proportion the
            outer split holds out (674 of 774). Sensitivity, not the primary B.
  B_var95   the rank that carries 95% of the squared Frobenius norm of D - a training-only rule the paper
            itself applies to the full matrix. Sensitivity.
  R4        the rank fixed at 4 a priori, chosen by nothing. A reference, not a corrected arm.
  D_mean    fitness in a double-drug environment predicted by averaging its two single-drug components
  D_sum     the same, added rather than averaged

There is exactly one fitted step whose scope differs between A and B - the rank selection - so the plan's
C_<step> and K_<step> conditions coincide with B and A respectively and are not run twice. rba4.run_conditions
makes the same choice when a pipeline has a single leaking stage.

Metric: R2 of predicted against measured fitness, per double-drug environment and averaged over the four
(`r2_mean_env`), which is the statistic the Results summarise ("Prediction accuracy across the four
double-drug environments ranged from 46% to 71%"). The pooled R2 over all 3,096 entries is recorded too.

Writes results/reproduction/N0422_metrics.tsv and results/predictions/N0422.tsv.gz.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.metrics import r2_score

from pipeline import (COMPONENTS, TEST_ENV, TRAIN_ENV, baseline, blocks, fit_basis, predict_ranks,
                      rank_inner, rank_oracle, rank_var95, recovers_training_coordinates)
from rba4 import record
from rba4.metrics import ROOT as RB

D = Path("/data/rba4/processed/N0422")
Z = np.load(D / "fitness.npz", allow_pickle=False)
F = Z["F"].astype(float)
BARCODE = Z["barcode"]
ENV = list(Z["env"])
ENV_IX = {e: i for i, e in enumerate(ENV)}
TR_E = np.array([ENV_IX[e] for e in TRAIN_ENV])
TE_E = np.array([ENV_IX[e] for e in TEST_ENV])
N = F.shape[0]

DATASET = f"Schmidlin et al. 12E fitness matrix ({N} mutants x {len(ENV)} environments)"
MODEL = "SVD bi-cross-validation, 8 single-drug training environments, 100 training mutants"
METRIC = "r2_mean_env"
TASK = "regression"
N_ITER = 100                 # "The selection of training mutants was resampled 100 times"
N_TRAIN_MUT = 100            # "We also included 100 mutants in the training data"
PAPER_SEED = 85281           # the seed of the released notebook's figure-2 cell
SEEDS = list(range(20))      # analysis_plan section 6: 20 repetitions
N_JOBS = 10
PUBLISHED = dict(r2_range=[0.46, 0.71], median_rank=4, reconstruction_r2_full_matrix=0.87,
                 replicate_r2_range=[0.42, 0.59])

#: the inner bi-cross-validation of condition B. `hold_env=3` is 8 x (4/12) rounded up, the outer split's own
#: environment proportion; `hold_mut=0.5` is the standard half-and-half block, because the outer split's own
#: mutant proportion would leave an inner training submatrix of 13 mutants (run as B_prop instead).
INNER = dict(hold_env=3, hold_mut=0.5, reps=20)
INNER_PROP = dict(hold_env=3, hold_mut=0.87, reps=20)


def one_seed(seed):
    """One repetition: N_ITER draws of N_TRAIN_MUT training mutants, every rank rule on the same draws."""
    rng = np.random.default_rng(seed)
    irng = np.random.default_rng(seed + 10_000_019)
    rules = ["A", "B", "B_prop", "B_var95", "R4"]
    acc = {c: np.zeros((N, len(TEST_ENV))) for c in rules}
    cnt = {c: np.zeros((N, len(TEST_ENV))) for c in rules}
    ranks = {c: [] for c in rules}
    mse_by_rank = np.zeros(len(TRAIN_ENV))
    for _ in range(N_ITER):
        tr_m = np.sort(rng.choice(N, N_TRAIN_MUT, replace=False))
        te_m = np.setdiff1d(np.arange(N), tr_m)
        A, preds, _ = predict_ranks(F, tr_m, te_m, TR_E, TE_E)
        mse_by_rank += np.array([np.mean((preds[k] - A) ** 2) for k in sorted(preds)])
        chosen = {"A": rank_oracle(A, preds),
                  "B": rank_inner(F, tr_m, TR_E, irng, **INNER),
                  "B_prop": rank_inner(F, tr_m, TR_E, irng, **INNER_PROP),
                  "B_var95": rank_var95(F[np.ix_(tr_m, TR_E)]),
                  "R4": 4}
        for c, k in chosen.items():
            ranks[c].append(k)
            acc[c][te_m] += preds[k]
            cnt[c][te_m] += 1
    out = {}
    for c in rules:
        assert (cnt[c] > 0).all(), "every mutant must be held out at least once"
        out[c] = acc[c] / cnt[c]
    return seed, out, ranks, mse_by_rank / N_ITER, cnt["A"][:, 0]


def as_run(condition, seed, P):
    """One (condition, seed) in the shape rba4.metrics.record expects: 774 x 4 entries, mutant-major."""
    idx = np.arange(N * len(TEST_ENV))
    y = F[:, TE_E].reshape(-1)
    p = np.asarray(P, float).reshape(-1)
    return dict(index=idx, y=y, score=p, pred=p, fold=np.tile(np.arange(len(TEST_ENV)), N),
                condition=condition, seed=int(seed), params=[{}], selected=[None])


def per_env_r2(P):
    return [float(r2_score(F[:, TE_E[j]], P[:, j])) for j in range(len(TEST_ENV))]


def boot_delta(Pa, Pb, n=1000, seed=0):
    """Paired bootstrap over mutants of the difference in mean per-environment R2.

    The mutant is the sampled unit: it contributes its four double-drug entries to both arms, and the same
    resampled mutants score A and B, so the two arms are paired exactly as the plan requires.
    """
    g = np.random.default_rng(seed)
    Y = F[:, TE_E]
    point = float(np.mean(per_env_r2(Pa)) - np.mean(per_env_r2(Pb)))
    v = []
    for _ in range(n):
        i = g.integers(0, N, N)
        ra = np.mean([r2_score(Y[i, j], Pa[i, j]) for j in range(len(TEST_ENV))])
        rb = np.mean([r2_score(Y[i, j], Pb[i, j]) for j in range(len(TEST_ENV))])
        v.append(ra - rb)
    v = np.asarray(v)
    return point, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


if __name__ == "__main__":
    t0 = time.time()

    # ---------------- section 9: the projection must return a training mutant's own coordinates -----------
    rng0 = np.random.default_rng(PAPER_SEED)
    tm = np.sort(rng0.choice(N, N_TRAIN_MUT, replace=False))
    proj_err = {k: recovers_training_coordinates(F[np.ix_(tm, TR_E)], k) for k in range(1, 9)}
    print("projection recovers U_k on the training mutants, max |error| by rank:",
          {k: f"{v:.2e}" for k, v in proj_err.items()}, flush=True)

    # the same check expressed on the prediction itself: a training mutant pushed through the held-out
    # pathway reproduces the rank-k model's own fit of its test-environment values
    A_, B_, C_, D_ = blocks(F, tm, tm, TR_E, TE_E)
    U_, s_, V_ = fit_basis(D_)
    k0 = 4
    self_pred = (D_ @ V_[:, :k0] / s_[:k0]) @ (U_[:, :k0].T @ C_)
    direct = U_[:, :k0] @ (U_[:, :k0].T @ C_)
    print(f"self-prediction equals the rank-{k0} model's own fit: max |diff| = "
          f"{np.abs(self_pred - direct).max():.2e}", flush=True)

    # ---------------- A0: the paper's own seed ----------------
    a0_seed, a0, a0_ranks, a0_curve, a0_held = one_seed(PAPER_SEED)
    a0_text = per_env_r2(a0["A"])
    print(f"A0 (seed {PAPER_SEED}) per-environment R2, averaged by barcode as the Methods describe: "
          f"{dict(zip(TEST_ENV, np.round(a0_text, 4)))}", flush=True)

    # the released notebook averages within (barcode, selected rank) groups instead; recomputed here so the
    # difference between the text's aggregation and the code's is visible rather than assumed
    rng = np.random.default_rng(PAPER_SEED)
    rows = []
    for _ in range(N_ITER):
        tr_m = np.sort(rng.choice(N, N_TRAIN_MUT, replace=False))
        te_m = np.setdiff1d(np.arange(N), tr_m)
        A, preds, _ = predict_ranks(F, tr_m, te_m, TR_E, TE_E)
        k = rank_oracle(A, preds)
        for a, mi in enumerate(te_m):
            for b in range(len(TEST_ENV)):
                rows.append((mi, b, k, preds[k][a, b]))
    nb = pd.DataFrame(rows, columns=["m", "e", "k", "pred"])
    gm = nb.groupby(["e", "k", "m"]).pred.mean().reset_index()
    a0_code = [float(r2_score(F[gm[gm.e == j].m.to_numpy(), TE_E[j]], gm[gm.e == j].pred.to_numpy()))
               for j in range(len(TEST_ENV))]
    print(f"A0 under the released notebook's groupby: {dict(zip(TEST_ENV, np.round(a0_code, 4)))}", flush=True)

    # ---------------- A, B and the rest, over 20 seeds ----------------
    res = Parallel(N_JOBS)(delayed(one_seed)(s) for s in SEEDS)
    print(f"{len(SEEDS)} seeds x {N_ITER} iterations in {time.time() - t0:.0f}s", flush=True)
    P = {(c, s): r[c] for s, r, _, _, _ in res for c in r}
    ranks = {c: [k for _, _, rk, _, _ in res for k in rk[c]] for c in res[0][2]}
    curve = np.mean([c for _, _, _, c, _ in res], axis=0)

    env_ix = {e: i for i, e in enumerate(ENV)}
    Dm = baseline(F, env_ix, "mean")
    Ds = baseline(F, env_ix, "sum")

    runs = []
    for (c, s), M in sorted(P.items()):
        runs.append(as_run(c, s, M))
    for s in SEEDS:                       # the baselines are deterministic; carried at every seed so that the
        runs.append(as_run("D_mean", s, Dm))   # paired bootstrap and the metrics table line up with A and B
        runs.append(as_run("D_sum", s, Ds))
    ids = np.array([f"{b}|{e}" for b in BARCODE for e in TEST_ENV])
    record("N0422", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

    # per-environment R2 and their mean, appended to the metrics file
    extra = []
    for (c, s), M in sorted(P.items()):
        r2 = per_env_r2(M)
        for j, e in enumerate(TEST_ENV):
            extra.append(dict(condition=c, seed=s, metric=f"r2_{e}", value=r2[j]))
        extra.append(dict(condition=c, seed=s, metric=METRIC, value=float(np.mean(r2))))
    for name, M in (("D_mean", Dm), ("D_sum", Ds)):
        r2 = per_env_r2(M)
        for s in SEEDS:
            for j, e in enumerate(TEST_ENV):
                extra.append(dict(condition=name, seed=s, metric=f"r2_{e}", value=r2[j]))
            extra.append(dict(condition=name, seed=s, metric=METRIC, value=float(np.mean(r2))))
    E = pd.DataFrame(extra)
    E.insert(0, "study_id", "N0422"); E.insert(1, "dataset", DATASET); E.insert(2, "model", MODEL)
    E["task"] = TASK
    f = RB / "results/reproduction/N0422_metrics.tsv"
    pd.concat([pd.read_csv(f, sep="\t"), E]).to_csv(f, sep="\t", index=False, float_format="%.6g")

    # ---------------- summary ----------------
    mean_of = lambda c: float(np.mean([np.mean(per_env_r2(P[c, s])) for s in SEEDS]))
    by_cond = {c: dict(r2_mean_env=mean_of(c),
                       r2_mean_env_sd=float(np.std([np.mean(per_env_r2(P[c, s])) for s in SEEDS], ddof=1)),
                       per_env={e: float(np.mean([per_env_r2(P[c, s])[j] for s in SEEDS]))
                                for j, e in enumerate(TEST_ENV)},
                       rank_median=float(np.median(ranks[c])),
                       rank_counts={int(k): int(v) for k, v in
                                    zip(*np.unique(ranks[c], return_counts=True))})
               for c in ranks}
    for name, M in (("D_mean", Dm), ("D_sum", Ds)):
        by_cond[name] = dict(r2_mean_env=float(np.mean(per_env_r2(M))), r2_mean_env_sd=0.0,
                             per_env={e: per_env_r2(M)[j] for j, e in enumerate(TEST_ENV)},
                             rank_median=None, rank_counts={})

    ci = {}
    for b in ("B", "B_prop", "B_var95", "R4", "D_mean", "D_sum"):
        pa = np.mean([P["A", s] for s in SEEDS], axis=0)
        pb = np.mean([P[b, s] for s in SEEDS], axis=0) if (b, SEEDS[0]) in P else (Dm if b == "D_mean" else Ds)
        ci[f"A_minus_{b}"] = list(boot_delta(pa, pb, seed=7))

    out = dict(
        n_mutants=int(N), n_environments=len(ENV), n_train_env=len(TRAIN_ENV), n_test_env=len(TEST_ENV),
        n_train_mutants=N_TRAIN_MUT, n_iterations=N_ITER, seeds=SEEDS,
        published=PUBLISHED,
        projection_check=dict(max_abs_error_by_rank={str(k): v for k, v in proj_err.items()},
                              self_prediction_max_abs_diff=float(np.abs(self_pred - direct).max())),
        A0=dict(seed=PAPER_SEED,
                per_env_by_barcode=dict(zip(TEST_ENV, a0_text)),
                per_env_notebook_groupby=dict(zip(TEST_ENV, a0_code)),
                r2_min=float(min(a0_text)), r2_max=float(max(a0_text)),
                r2_mean_env=float(np.mean(a0_text)),
                rank_median=float(np.median(a0_ranks["A"])),
                rank_counts={int(k): int(v) for k, v in zip(*np.unique(a0_ranks["A"], return_counts=True))},
                times_held_out=dict(min=int(a0_held.min()), median=float(np.median(a0_held)),
                                    max=int(a0_held.max()))),
        mse_per_entry_by_rank_on_block_A={str(k + 1): float(v) for k, v in enumerate(curve)},
        metrics_by_condition=by_cond,
        delta_A_minus_B_r2_mean_env=by_cond["A"]["r2_mean_env"] - by_cond["B"]["r2_mean_env"],
        ci_r2_mean_env=ci,
        n_selected_all_samples=None,
        rank_selected_A_median=float(np.median(ranks["A"])),
        rank_selected_B_median=float(np.median(ranks["B"])),
        interaction="not applicable: one fitted step differs between A and B, so C_rank == B and K_rank == A",
        seconds=float(time.time() - t0))
    (ROOT / "studies/N0422/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published",)}, indent=1, default=float))
