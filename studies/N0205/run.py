"""N0205: the 32-mcrmRNA LASSO-Cox risk model, with the two screens fitted on all patients (A, the paper's
order) and inside the training two-thirds (B).

Conditions (analysis_plan section 2)
  A0        the paper's own order and its own evaluation sets: the univariate Cox screen and the co-expression
            filter on all patients, the LASSO fitted on the training two-thirds, and the risk score scored on
            the testing third, on the training two-thirds and on the entire cohort - the three numbers the
            Results section prints (0.781 / 0.633 / 0.734). A0's testing-third figure is condition A.
  A         the same, on the 20 shared outer 2:1 splits, testing third only
  B         both screens fitted inside the training two-thirds
  C_ucox / C_coexp, K_ucox / K_coexp    one step moved at a time

Metric. The paper reports its 0.781 / 0.633 / 0.734 as "area under the curve (AUC) values of the prognostic
model" taken from calibration plots, with no horizon; the only horizon-free discrimination measure the
riskRegression package produces for a risk score is the concordance index, and the entire-cohort value 0.734
sits in the middle of the paper's own 1-, 3- and 5-year time-dependent AUCs (0.722 / 0.771 / 0.775), which is
what a C index does. The primary metric is therefore `cindex`, declared in meta.yaml before the run, and the
time-dependent AUCs at 1, 3 and 5 years are recorded for every condition alongside it.

Writes results/reproduction/N0205_metrics.tsv and results/predictions/N0205.tsv.gz.
"""
import json
import pickle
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
from rba4 import Pipe, Stage, oof, record, run_conditions, splits, summarise
from rba4.metrics import ROOT as RB, cindex
from pipeline import CoxLassoCV, CuproptosisCoexp, UniCox, survival_roc_km

D = Path("/data/rba4/processed/N0205")
L = pd.read_pickle(D / "expr.pkl")
clin = pd.read_csv(D / "clin.tsv", sep="\t")
CUP = pd.read_csv(D / "cuproptosis.tsv", sep="\t").gene.tolist()
assert list(L.index) == list(clin["sample"])

genes = np.array(L.columns)
X = np.hstack([L.to_numpy(float), L[CUP].to_numpy(float)])      # [mRNA block | cuproptosis reference block]
y = np.column_stack([clin.time.to_numpy(float), clin.event.to_numpy(float)])
ids = np.array(clin["sample"])
N_REF = len(CUP)

TASK = "survival"
DATASET = f"TCGA-HNSC (n={len(y)})"
MODEL = "LASSO-Cox mcrmRNA risk score"
METRIC = "cindex"
TEST_SIZE = 1.0 / 3.0                 # "randomly allocated into a training set and a testing set at a ratio of 2:1"
SEEDS = range(20)
N_JOBS = 6
YEARS = {"1y": 365.0, "3y": 365.0 * 3, "5y": 365.0 * 5}
PUBLISHED = dict(auc_training=0.781, auc_testing=0.633, auc_entire=0.734,
                 td_auc_entire={"1y": 0.722, "3y": 0.771, "5y": 0.775},
                 td_auc_GSE41613={"1y": 0.698, "3y": 0.683, "5y": 0.701}, auc_GSE41613=0.700,
                 n_patients=494, n_train=329, n_test=165, n_mrna=18192,
                 n_univariate_cox=2721, n_crmRNA=346, n_mrmRNA=297, n_mcrmRNA=297, n_model=32)


def pipe():
    return Pipe([Stage("ucox", UniCox(alpha=0.05, n_ref=N_REF), leak="L1"),
                 Stage("coexp", CuproptosisCoexp(n_ref=N_REF), leak="L2")],
                CoxLassoCV(cv=10))


def fold_metrics(yy, risk):
    out = {"cindex": float(cindex(yy[:, 0], yy[:, 1], risk))}
    for tag, h in YEARS.items():
        out[f"auroc_{tag}"] = float(survival_roc_km(yy[:, 0], yy[:, 1], risk, h))
    return out


if __name__ == "__main__":
    t0 = time.time()

    # ---------------- the cascade under the authors' order, on every patient ----------------
    u = UniCox(alpha=0.05, n_ref=N_REF).fit(X, y)
    Z = u.transform(X)
    co = CuproptosisCoexp(n_ref=N_REF).fit(Z)
    co_p = CuproptosisCoexp(n_ref=N_REF, method="pearson").fit(Z)
    W = co.transform(Z)
    names_screen = genes[u.mask_]
    names_co = names_screen[co.mask_]
    est_all = CoxLassoCV(cv=10).fit(W, y)
    signature = [str(g) for g in names_co[est_all.features_]]
    risk_all = est_all.predict(W)
    print(f"all-patient cascade: {X.shape[1] - N_REF} -> {u.mask_.sum()} univariate Cox "
          f"-> {co.mask_.sum()} cuproptosis-correlated -> {len(signature)} in the model", flush=True)

    # ---------------- A0: the paper's own 2:1 split, all three evaluation sets ----------------
    def a0(seed):
        tr, te = splits(y, "holdout_reg", 10, seed, None, TEST_SIZE)[0]
        m = CoxLassoCV(cv=10, random_state=seed).fit(W[tr], y[tr])
        r = m.predict(W)
        return dict(seed=int(seed), n_train=int(len(tr)), n_test=int(len(te)),
                    n_features=int(len(m.features_)),
                    training=fold_metrics(y[tr], r[tr]), testing=fold_metrics(y[te], r[te]),
                    entire=fold_metrics(y, r))

    A0 = Parallel(N_JOBS)(delayed(a0)(s) for s in SEEDS)
    print(f"A0 over {len(SEEDS)} seeds in {time.time() - t0:.0f}s", flush=True)

    # ---------------- A, B, C, K ----------------
    CACHE = D / "runs.pkl"
    if CACHE.exists():
        runs = pickle.load(open(CACHE, "rb"))
        print("conditions loaded from", CACHE, flush=True)
    else:
        runs = run_conditions(pipe(), X, y, "holdout_reg", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=N_JOBS)
        pickle.dump(runs, open(CACHE, "wb"))
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)

    t = record("N0205", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

    # the paper's own metric, appended to the metrics file (rba4.evaluate gives only the C index for survival)
    rows = []
    for r in runs:
        for tag, h in YEARS.items():
            rows.append(dict(study_id="N0205", dataset=DATASET, model=MODEL, condition=r["condition"],
                             seed=r["seed"], metric=f"auroc_{tag}",
                             value=survival_roc_km(r["y"][:, 0], r["y"][:, 1], np.asarray(r["score"], float), h),
                             task=TASK))
    f = RB / "results/reproduction/N0205_metrics.tsv"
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
    allm = pd.concat([S.assign(dataset=DATASET), pd.DataFrame(rows)[["condition", "seed", "metric", "value"]]])
    conds = sorted({r["condition"] for r in runs})
    by = {m: allm[allm.metric == m].groupby("condition").value.agg(["mean", "std"]).to_dict("index")
          for m in ["cindex"] + [f"auroc_{t_}" for t_ in YEARS]}

    nsel = {}
    for r in runs:
        v = [x for x in r["selected"] if x is not None]
        if v:
            # core.one_fold records the last stage with get_support, i.e. the co-expression filter's mask
            nsel.setdefault(r["condition"], []).extend(len(x) for x in v)

    # Stability of the selection itself, in gene names rather than column positions: for each outer split,
    # refit the two screens on the training rows alone and compare the gene set with the one the authors'
    # order produces on every patient. `core.one_fold` cannot answer this, because the mask it stores is
    # indexed against whatever the preceding stage left, which differs from fold to fold.
    jf = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))

    def per_fold_selection(seed):
        tr, _ = splits(y, "holdout_reg", 10, seed, None, TEST_SIZE)[0]
        uu = UniCox(alpha=0.05, n_ref=N_REF).fit(X[tr], y[tr])
        cc = CuproptosisCoexp(n_ref=N_REF).fit(uu.transform(X[tr]))
        s1 = set(genes[uu.mask_])
        return dict(seed=int(seed), n_screen=int(uu.mask_.sum()), n_coexp=int(cc.mask_.sum()),
                    jaccard_screen=jf(s1, set(names_screen)),
                    jaccard_coexp=jf(set(genes[uu.mask_][cc.mask_]), set(names_co)))

    fold_sel = Parallel(N_JOBS)(delayed(per_fold_selection)(s) for s in SEEDS)
    print(f"per-fold selection stability done in {time.time() - t0:.0f}s", flush=True)

    out = dict(
        n_patients=int(len(y)), n_events=int(y[:, 1].sum()), n_mrna=int(X.shape[1] - N_REF),
        published=PUBLISHED,
        cascade_on_all_patients=dict(
            n_univariate_cox=int(u.mask_.sum()),
            n_cuproptosis_correlated_spearman=int(co.mask_.sum()),
            n_cuproptosis_correlated_pearson=int(co_p.mask_.sum()),
            n_in_model=int(len(signature)), lasso_alpha=float(est_all.alpha_), signature=signature,
            resubstitution=fold_metrics(y, risk_all)),
        n_selected_all_samples=int(u.mask_.sum()),
        n_in_model_all_samples=int(len(signature)),
        A0=dict(per_seed=A0, mean={k: {m: float(np.nanmean([a[k][m] for a in A0]))
                                       for m in A0[0]["training"]} for k in ("training", "testing", "entire")},
                sd={k: {m: float(np.nanstd([a[k][m] for a in A0], ddof=1)) for m in A0[0]["training"]}
                    for k in ("training", "testing", "entire")},
                n_features_mean=float(np.mean([a["n_features"] for a in A0]))),
        metrics_by_condition=by,
        n_coexp_output_by_condition={c: dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v)))
                                     for c, v in nsel.items()},
        per_fold_selection=fold_sel,
        jaccard_to_all_sample_selection=dict(
            screen=float(np.mean([f["jaccard_screen"] for f in fold_sel])),
            coexp=float(np.mean([f["jaccard_coexp"] for f in fold_sel])),
            n_screen_median=float(np.median([f["n_screen"] for f in fold_sel])),
            n_coexp_median=float(np.median([f["n_coexp"] for f in fold_sel]))),
        ci_A_vs_B=dict(cindex=list(paired(ci_fn)),
                       **{f"auroc_{t_}": list(paired(mk(h))) for t_, h in YEARS.items()}),
        ci_A_vs_C={c: list(paired(ci_fn, a="A", b=c)) for c in ("C_ucox", "C_coexp")},
        ci_B_vs_K={c: list(paired(ci_fn, a=c, b="B")) for c in ("K_ucox", "K_coexp")},
        n_test=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
        seeds=list(SEEDS), test_size=TEST_SIZE, conditions=conds, seconds=float(time.time() - t0),
    )
    c = by["cindex"]
    out["delta_A_minus_B_cindex"] = float(c["A"]["mean"] - c["B"]["mean"])
    out["interaction_cindex"] = float(out["delta_A_minus_B_cindex"]
                                      - sum(c["A"]["mean"] - c[f"C_{s}"]["mean"] for s in ("ucox", "coexp")))
    (ROOT / "studies/N0205/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "A0", "cascade_on_all_patients")},
                     indent=1, default=float))
    print("signature:", signature)
