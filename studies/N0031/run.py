"""N0031: the paper's stacking ensemble with the synthetic samples generated before the split (A) and inside it (B).

Three dataset variants of the paper are reproduced as three resampling settings on the one 309-row table:
  actual      no resampling at all (the headline 93.53% accuracy); only the min-max scaling can leak
  balanced    SMOTE to an equal class count, i.e. 528 rows  (sampling_strategy='auto', k_neighbors=5)
  upsampled   SMOTE to 1,194 / 1,193 rows per class, i.e. the 2,387-row "upsampled" dataset

Conditions per variant: A (section 4's order: augment the whole table, min-max scale the whole table, then
split), B (both inside the outer training part), C_/K_ per step, and A0, which additionally evaluates on the
synthetic rows that fall in the test partition, as the paper's own evaluation did. A, B, C and K evaluate only
the 309 real samples; A0 is reported separately and never compared with B.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedShuffleSplit
from imblearn.over_sampling import SMOTE
from rba4 import Pipe, Stage, Oversample, oof, splits, evaluate, record, paired_ci, save_predictions
from pipeline import stacking, TEST_SIZE, SEEDS

D = Path("/data/rba4/processed/N0031")
X = np.load(D / "X.npy"); y = np.load(D / "y.npy")
cols = (D / "columns.txt").read_text().split("\n")
assert X.shape == (309, 15) and (y == 1).sum() == 270 and (y == 0).sum() == 39
ids = np.array([f"s{i:03d}" for i in range(len(y))])

N_UP = {0: 1194, 1: 1193}     # 2,387 rows, both classes synthetically enlarged (paper, section 4)
VARIANTS = {
    "actual":    None,
    "balanced":  SMOTE(sampling_strategy="auto", k_neighbors=5),
    "upsampled": SMOTE(sampling_strategy=N_UP, k_neighbors=5),
}


def pipe(sampler):
    st = []
    if sampler is not None:
        st.append(Stage("smote", Oversample(sampler=sampler), kind="resample", leak="L5"))
    st.append(Stage("scale", MinMaxScaler(), leak="L2"))
    return Pipe(st, stacking())


def conditions(sampler):
    names = [s.name for s in pipe(sampler).stages if s.leak]
    c = {"A": set(names), "B": set()}
    if len(names) > 1:
        for s in names: c[f"C_{s}"] = set(names) - {s}; c[f"K_{s}"] = {s}
    return c


def a0(sampler, seed):
    """The paper's own evaluation: augment the whole table, min-max scale it, split, and test on the split's
    test part, synthetic rows included."""
    if sampler is None:
        Xa, ya, src = X, y, ids
    else:
        s = SMOTE(**{**sampler.get_params(), "random_state": seed})
        Xa, ya = s.fit_resample(X, y)
        Xa, ya = np.asarray(Xa), np.asarray(ya)
        src = np.concatenate([ids, [f"syn{i:05d}" for i in range(len(ya) - len(y))]])
    Z = MinMaxScaler().fit_transform(Xa)
    tr, te = next(iter(StratifiedShuffleSplit(1, test_size=TEST_SIZE, random_state=seed).split(Z, ya)))
    e = stacking(); e.fit(Z[tr], ya[tr])
    return dict(index=te, y=ya[te], score=e.predict_proba(Z[te])[:, 1], pred=e.predict(Z[te]),
                fold=np.zeros(len(te), int), params=[{}], selected=[None], condition="A0", seed=seed,
                ids=src)


def one(sampler, c, leaky, seed):
    r = oof(pipe(sampler), X, y, splits(y, "holdout", seed=seed, test_size=TEST_SIZE), leaky, seed, n_jobs=1)
    r.update(condition=c, seed=seed); return r


from joblib import Parallel, delayed
N_JOBS = 8

out = {}
for vi, (variant, sampler) in enumerate(VARIANTS.items()):
    p, conds = pipe(sampler), conditions(sampler)
    jobs = [(c, leaky, seed) for c, leaky in conds.items() for seed in SEEDS]
    runs = Parallel(N_JOBS, verbose=5)(delayed(one)(sampler, c, leaky, s) for c, leaky, s in jobs)
    a0runs = Parallel(N_JOBS, verbose=5)(delayed(a0)(sampler, s) for s in SEEDS)
    suffix = "" if variant == "actual" else f"_{variant}"
    record("N0031", runs + a0runs, "binary", dataset=variant, model="stacking (LR, CB, XGB, RF, ET)",
           ids=None, suffix=suffix, append=vi > 0)
    # the predictions file needs real sample names for A/B and synthetic names for A0
    for r in runs: r["sample"] = ids[r["index"]]
    for r in a0runs: r["sample"] = r.pop("ids")[r["index"]]
    pd.concat([pd.DataFrame(dict(sample=r["sample"], index=r["index"], condition=r["condition"], seed=r["seed"],
                                fold=r["fold"], y=r["y"], score=r["score"], pred=r["pred"])) for r in runs + a0runs]
              ).to_csv(ROOT / f"results/predictions/N0031{suffix}.tsv.gz", sep="\t", index=False, float_format="%.6g")

    acc = lambda c: float(np.mean([(r["pred"] == r["y"]).mean() for r in runs + a0runs if r["condition"] == c]))
    out[variant] = dict(n_rows_evaluated_A=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
                        n_rows_evaluated_A0=int(np.mean([len(r["y"]) for r in a0runs])),
                        accuracy={c: acc(c) for c in list(conds) + ["A0"]},
                        auroc={c: float(np.mean([evaluate(r["y"], r["score"], r["pred"])["auroc"]
                                                 for r in runs + a0runs if r["condition"] == c]))
                               for c in list(conds) + ["A0"]},
                        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc", "f1", "mcc")})
    if len(conds) > 2:
        out[variant]["ci_A_vs_C"] = {s: list(map(float, paired_ci(runs, "accuracy", a="A", b=f"C_{s}")))
                                     for s in ("smote", "scale")}
    print(variant, json.dumps(out[variant], indent=1))

out["published"] = {
    "actual_stacking_accuracy": 0.9353, "balanced_stacking_accuracy_after_splitting": 0.9567,
    "upsampled_stacking_accuracy_after_splitting": 0.9994,
    "balanced_stacking_accuracy_before_splitting": 0.9378, "upsampled_stacking_accuracy_before_splitting": 0.9743,
    "source": "Table 10 (actual, balanced, upsampled) and Table 9 (before/after splitting)",
    "confusion_table_8_actual_stacking": dict(TP=78, FP=3, FN=3, TN=9, total=93),
}
out["test_size"] = TEST_SIZE
out["seeds"] = list(SEEDS)
(ROOT / "studies/N0031/results.json").write_text(json.dumps(out, indent=1))
print("written results.json")
