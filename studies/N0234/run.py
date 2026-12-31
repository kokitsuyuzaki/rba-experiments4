"""N0234: the eight-BMRG prognostic signature, with the two screens fitted on all KIRC cases (A, the paper's
order) and inside the training half of each 1:1 split (B).

Conditions (analysis_plan section 2)
  A0        the paper's own order and its own evaluation sets: the tumour-versus-normal screen and the
            univariate Cox screen on every case, the LASSO and the multivariable Cox on the training half, and
            the risk score scored on the training half, the test half and the full set - the three triples of
            1-, 3- and 5-year AUCs the Results section prints. A0's test-half triple is condition A.
  A         the same order, on the 20 shared outer 1:1 splits, test half only
  B         both screens fitted inside the training half
  C_de / C_ucox, K_de / K_ucox         one step moved at a time

Metric: the 5-year time-dependent AUC, which is the figure the abstract leads with ("the areas under the
curves (AUCs), which was 0.731" - the third of the full set's 0.747 / 0.706 / 0.731). The 1- and 3-year AUCs
and the C index are recorded for every condition alongside it.

Writes results/reproduction/N0234_metrics.tsv and results/predictions/N0234.tsv.gz.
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
from rba4 import Pipe, Stage, record, run_conditions, splits, summarise
from rba4.metrics import ROOT as RB, cindex
from pipeline import DiffExpress, LassoMultiCox, UniCox, survival_roc_km

D = Path("/data/rba4/processed/N0234")
T = pd.read_pickle(D / "tumour.pkl")
NORM = pd.read_pickle(D / "normal.pkl")
clin = pd.read_csv(D / "clin.tsv", sep="\t")
assert list(T.index) == list(clin["sample"]) and list(T.columns) == list(NORM.columns)

X = T.to_numpy(float)
y = np.column_stack([clin.time.to_numpy(float), clin.event.to_numpy(float)])
genes = np.array(T.columns)
ids = np.array(clin["sample"])
NORMAL = NORM.to_numpy(float)

TASK = "survival"
DATASET = f"TCGA-KIRC (n={len(y)} tumours, {len(NORM)} normals)"
MODEL = "eight-BMRG Cox risk score"
METRIC = "auroc_5y"
TEST_SIZE = 0.5                       # "randomly assigned to a test set or a training set with a ratio of 1:1"
SEEDS = range(20)
N_JOBS = 6
YEARS = {"1y": 365.0, "3y": 365.0 * 3, "5y": 365.0 * 5}
PUBLISHED = dict(
    td_auc_full={"1y": 0.747, "3y": 0.706, "5y": 0.731},
    td_auc_test={"1y": 0.722, "3y": 0.663, "5y": 0.700},
    td_auc_train={"1y": 0.787, "3y": 0.759, "5y": 0.766},
    abstract_auc=0.731, n_tumour=539, n_normal=72, n_bmrg=224, n_deg=33, n_lasso=13, n_model=8,
    signature=["COL4A4", "FREM1", "CSPG4", "COL4A5", "ITGB6", "ADAMTS14", "MMP17", "THBS4"])


def pipe():
    return Pipe([Stage("de", DiffExpress(normal=NORMAL), leak="L2"),
                 Stage("ucox", UniCox(alpha=0.05), leak="L1")],
                LassoMultiCox(cv=10))


def fold_metrics(yy, risk):
    out = {"cindex": float(cindex(yy[:, 0], yy[:, 1], risk))}
    for tag, h in YEARS.items():
        out[f"auroc_{tag}"] = float(survival_roc_km(yy[:, 0], yy[:, 1], risk, h))
    return out


if __name__ == "__main__":
    t0 = time.time()

    # ---------------- the cascade under the authors' order, on every case ----------------
    de = DiffExpress(normal=NORMAL).fit(X)
    Z = de.transform(X)
    u = UniCox(alpha=0.05).fit(Z, y)
    W = u.transform(Z)
    names = genes[de.mask_][u.mask_]
    est_all = LassoMultiCox(cv=10).fit(W, y)
    signature = [str(g) for g in names[est_all.features_]]
    risk_all = est_all.predict(W)
    print(f"all-case cascade: {X.shape[1]} BMRGs -> {de.mask_.sum()} DEG -> {u.mask_.sum()} univariate Cox "
          f"-> {len(est_all.lasso_)} LASSO -> {len(signature)} in the model", flush=True)

    # ---------------- A0: the paper's own 1:1 split, all three evaluation sets ----------------
    def a0(seed):
        tr, te = splits(y, "holdout_reg", 10, seed, None, TEST_SIZE)[0]
        m = LassoMultiCox(cv=10, random_state=seed).fit(W[tr], y[tr])
        r = m.predict(W)
        return dict(seed=int(seed), n_train=int(len(tr)), n_test=int(len(te)),
                    n_lasso=int(len(m.lasso_)), n_features=int(len(m.features_)),
                    features=[str(g) for g in names[m.features_]],
                    training=fold_metrics(y[tr], r[tr]), testing=fold_metrics(y[te], r[te]),
                    full=fold_metrics(y, r))

    A0 = Parallel(N_JOBS)(delayed(a0)(s) for s in SEEDS)
    print(f"A0 over {len(SEEDS)} seeds in {time.time() - t0:.0f}s", flush=True)

    # ---------------- A, B, C, K ----------------
    runs = run_conditions(pipe(), X, y, "holdout_reg", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=N_JOBS)
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)
    record("N0234", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

    rows = []
    for r in runs:
        for tag, h in YEARS.items():
            rows.append(dict(study_id="N0234", dataset=DATASET, model=MODEL, condition=r["condition"],
                             seed=r["seed"], metric=f"auroc_{tag}",
                             value=survival_roc_km(r["y"][:, 0], r["y"][:, 1], np.asarray(r["score"], float), h),
                             task=TASK))
    f = RB / "results/reproduction/N0234_metrics.tsv"
    pd.concat([pd.read_csv(f, sep="\t"), pd.DataFrame(rows)]).to_csv(f, sep="\t", index=False, float_format="%.6g")

    # ---------------- paired bootstrap on the paper's own statistic ----------------
    def paired(metric_fn, a="A", b="B", n=1000, seed=0):
        d = {(r["condition"], r["seed"]): r for r in runs}
        ss = sorted({s for c, s in d if c == a})
        g = np.random.default_rng(seed)
        al = lambda r: (lambda o: (r["index"][o], r["y"][o], np.asarray(r["score"], float)[o]))(
            np.argsort(r["index"], kind="stable"))
        A, B = [al(d[a, s]) for s in ss], [al(d[b, s]) for s in ss]
        for x, z in zip(A, B):
            assert np.array_equal(x[0], z[0]), "A and B evaluate different samples"
        point = float(np.nanmean([metric_fn(x) - metric_fn(z) for x, z in zip(A, B)]))
        bs = []
        for k in range(n):
            j = k % len(ss)
            i = g.integers(0, len(A[j][0]), len(A[j][0]))
            sub = lambda R: (R[0][i], R[1][i], R[2][i])
            try:
                bs.append(metric_fn(sub(A[j])) - metric_fn(sub(B[j])))
            except Exception:
                continue
        v = np.array(bs, float)
        return point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

    ci_fn = lambda R: cindex(R[1][:, 0], R[1][:, 1], R[2])
    mk = lambda h: (lambda R: survival_roc_km(R[1][:, 0], R[1][:, 1], R[2], h))

    S = summarise(runs, TASK)
    allm = pd.concat([S[["condition", "seed", "metric", "value"]],
                      pd.DataFrame(rows)[["condition", "seed", "metric", "value"]]])
    by = {m: allm[allm.metric == m].groupby("condition").value.agg(["mean", "std"]).to_dict("index")
          for m in ["cindex"] + [f"auroc_{t_}" for t_ in YEARS]}

    nsel = {}
    for r in runs:
        v = [x for x in r["selected"] if x is not None]
        if v:
            # core.one_fold records the last stage with get_support, i.e. the univariate Cox screen's mask,
            # whose column positions are indexed against whatever the differential-expression step left
            nsel.setdefault(r["condition"], []).extend(len(x) for x in v)

    # Stability of the selection itself, in gene names rather than column positions: for each outer split,
    # refit both screens on the training half alone and compare the gene sets with the ones the authors'
    # order produces on every case.
    jf = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))

    def per_fold_selection(seed):
        tr, _ = splits(y, "holdout_reg", 10, seed, None, TEST_SIZE)[0]
        dd = DiffExpress(normal=NORMAL).fit(X[tr])
        uu = UniCox(alpha=0.05).fit(dd.transform(X[tr]), y[tr])
        g_de = set(genes[dd.mask_])
        g_cox = set(genes[dd.mask_][uu.mask_])
        return dict(seed=int(seed), n_deg=len(g_de), n_univariate_cox=len(g_cox),
                    jaccard_deg=jf(g_de, set(genes[de.mask_])), jaccard_cox=jf(g_cox, set(names)))

    fold_sel = [per_fold_selection(s) for s in SEEDS]
    print(f"per-fold selection stability done in {time.time() - t0:.0f}s", flush=True)

    out = dict(
        n_tumour=int(len(y)), n_normal=int(len(NORM)), n_events=int(y[:, 1].sum()), n_bmrg=int(X.shape[1]),
        published=PUBLISHED,
        cascade_on_all_cases=dict(
            n_deg=int(de.mask_.sum()), deg=[str(g) for g in genes[de.mask_]],
            n_univariate_cox=int(u.mask_.sum()), univariate_cox=[str(g) for g in names],
            n_lasso=int(len(est_all.lasso_)), n_in_model=int(len(signature)), signature=signature,
            lasso_alpha=float(est_all.alpha_),
            published_signature_recovered=sorted(set(PUBLISHED["signature"]) & set(signature)),
            published_signature_in_deg=sorted(set(PUBLISHED["signature"]) & set(genes[de.mask_])),
            resubstitution=fold_metrics(y, risk_all)),
        n_selected_all_samples=int(u.mask_.sum()),
        n_deg_all_samples=int(de.mask_.sum()),
        n_in_model_all_samples=int(len(signature)),
        A0=dict(per_seed=A0,
                mean={k: {m: float(np.nanmean([a[k][m] for a in A0])) for m in A0[0]["training"]}
                      for k in ("training", "testing", "full")},
                sd={k: {m: float(np.nanstd([a[k][m] for a in A0], ddof=1)) for m in A0[0]["training"]}
                    for k in ("training", "testing", "full")},
                n_lasso_mean=float(np.mean([a["n_lasso"] for a in A0])),
                n_features_mean=float(np.mean([a["n_features"] for a in A0]))),
        metrics_by_condition=by,
        n_selected_by_condition={c: dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v)))
                                 for c, v in nsel.items()},
        per_fold_selection=fold_sel,
        jaccard_to_all_sample_selection=dict(
            deg=float(np.mean([f["jaccard_deg"] for f in fold_sel])),
            univariate_cox=float(np.mean([f["jaccard_cox"] for f in fold_sel])),
            n_deg_median=float(np.median([f["n_deg"] for f in fold_sel])),
            n_cox_median=float(np.median([f["n_univariate_cox"] for f in fold_sel]))),
        ci_A_vs_B=dict(cindex=list(paired(ci_fn)),
                       **{f"auroc_{t_}": list(paired(mk(h))) for t_, h in YEARS.items()}),
        ci_A_vs_C={c: list(paired(mk(YEARS["5y"]), a="A", b=c)) for c in ("C_de", "C_ucox")},
        ci_B_vs_K={c: list(paired(mk(YEARS["5y"]), a=c, b="B")) for c in ("K_de", "K_ucox")},
        n_test=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
        seeds=list(SEEDS), test_size=TEST_SIZE, seconds=float(time.time() - t0),
    )
    a = by[METRIC]
    out["delta_A_minus_B_auroc_5y"] = float(a["A"]["mean"] - a["B"]["mean"])
    out["interaction_auroc_5y"] = float(out["delta_A_minus_B_auroc_5y"]
                                        - sum(a["A"]["mean"] - a[f"C_{s}"]["mean"] for s in ("de", "ucox")))
    (ROOT / "studies/N0234/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "A0", "cascade_on_all_cases")},
                     indent=1, default=float))
    print("signature:", signature)
