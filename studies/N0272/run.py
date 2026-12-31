"""N0272: quantile normalisation and the most-variable-probe filter are fitted on all 255 samples.

"Data were normalized using the stratified quantile normalization procedure implemented in the
'preprocessQuantile' minfi function", "a detected batch effect (Slide) was corrected using the
'ComBat' method", "The most variable CpG probes were selected based on their Standard Deviation
(SD cutoff: 0.4, n = 48,452 probes) among all samples" -- and only then "For each comparison,
training (80%) and validation (20%) samples were randomly selected".

Two of those three steps are audited here.  The ComBat correction cannot be: BioStudies S-BSST831
contains the two beta matrices and no sample sheet, so the Slide of each sample is not public.
Condition B therefore still carries whatever the Slide correction contributed, and the A - B reported
here is a lower bound on the full correction.

Conditions
  A                      quantile normalisation and the SD filter fitted on all 255 samples
  B                      both fitted on the 80% training part of the split
  C_qnorm / K_sdfilter   only the normalisation corrected
  C_sdfilter / K_qnorm   only the probe filter corrected
  D                      age and sex, the only other variables Table S5 provides
Boruta runs on the training part in every condition, as the paper describes, and is never leaky.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import QuantileNorm, Logit2, SdKeep, BorutaSelect, SD_CUT, BORUTA_ITER

D = Path("/data/rba4/processed/N0272")
TEST_SIZE = 0.2
SEEDS = range(20)
NJOBS = 4


def main():
    X = np.load(D / "beta_raw.npy", mmap_mode="r")
    s5 = pd.read_pickle(D / "samples.pkl")
    y = s5.eht.to_numpy(int)
    strat = s5.Hypertension_type.to_numpy()
    ids = s5.col.to_numpy()

    pipe = Pipe([Stage("qnorm", QuantileNorm(), leak="L2"),
                 Stage("mval", Logit2(), leak=""),
                 Stage("sdfilter", SdKeep(), leak="L2"),
                 Stage("boruta", BorutaSelect(), leak="")],
                LogisticRegression(max_iter=5000, class_weight="balanced"))
    SETS = {"A": ("qnorm", "sdfilter"), "B": (), "only_qnorm": ("qnorm",), "only_sdfilter": ("sdfilter",)}
    ALIAS = {"A": ["A"], "B": ["B"], "only_qnorm": ["K_qnorm", "C_sdfilter"],
             "only_sdfilter": ["K_sdfilter", "C_qnorm"]}

    def split(seed):
        return [(tr, te) for tr, te in StratifiedShuffleSplit(
            1, test_size=TEST_SIZE, random_state=seed).split(np.arange(len(y)), strat)]

    def one(seed, key):
        """One repetition of one condition set.  Boruta on 48,000 probes is the cost, so the work is
        spread over (seed, condition set) pairs rather than over folds: there is one fold apiece."""
        t0 = time.time()
        r = oof(pipe, X, y, split(seed), SETS[key], seed=seed, nested=False, n_jobs=1)
        print(f"seed {seed} {key}: {round(time.time() - t0, 1)} s", flush=True)
        return seed, key, r

    jobs = [(seed, key) for seed in SEEDS for key in SETS]
    done = Parallel(n_jobs=NJOBS, verbose=0)(delayed(one)(s, k) for s, k in jobs)

    runs = []
    for seed, key, r in done:
        for name in ALIAS[key]:
            runs.append({**r, "condition": name, "seed": seed})
    base = np.column_stack([s5.Age.to_numpy(float), (s5.Sex == "M").to_numpy(float)])
    for seed in SEEDS:
        rd = oof(Pipe([], LogisticRegression(max_iter=5000, class_weight="balanced")),
                 base, y, split(seed), (), seed=seed, nested=False)
        runs.append({**rd, "condition": "D", "seed": seed})

    record("N0272", runs, "binary", dataset="S-BSST831 whole-blood EPIC methylome, EHT vs PHT",
           model="logistic regression", ids=ids)

    mean = lambda c, m: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[m]
                                       for r in runs if r["condition"] == c]))
    conds = ["A", "B", "K_qnorm", "C_qnorm", "K_sdfilter", "C_sdfilter", "D"]
    sel = lambda c: [len(s) for r in runs if r["condition"] == c for s in r["selected"] if s is not None]
    out = dict(
        published_value=0.74,
        published_claim="balanced accuracy against PHT reached ... 0.74 for EHT using LR",
        cohort=dict(n=len(y), n_eht=int(y.sum()), n_pht=int((y == 0).sum()),
                    n_probes=int(X.shape[1]), seeds=len(list(SEEDS)), test_size=TEST_SIZE),
        balanced_accuracy={c: mean(c, "balanced_accuracy") for c in conds},
        auroc={c: mean(c, "auroc") for c in conds},
        accuracy={c: mean(c, "accuracy") for c in conds},
        sensitivity={c: mean(c, "sensitivity") for c in conds},
        specificity={c: mean(c, "specificity") for c in conds},
        ci={f"A_vs_{b}": {m: list(map(float, paired_ci(runs, m, a="A", b=b)))
                          for m in ("balanced_accuracy", "auroc")} for b in ("B", "C_qnorm", "C_sdfilter")},
        n_boruta_selected_median={c: float(np.median(sel(c))) if sel(c) else None for c in conds[:-1]},
        combat_slide="not reproducible: S-BSST831 has no sample sheet, so Slide is not public",
        prepare_report=json.loads((D / "prepare_report.json").read_text()),
    )
    dAB = out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["B"]
    out["interaction_balanced_accuracy"] = dAB - (
        (out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["C_qnorm"]) +
        (out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["C_sdfilter"]))
    (ROOT / "studies/N0272/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
