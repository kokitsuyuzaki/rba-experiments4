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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci

D = Path("/data/rba4/processed/N0272")
SD_CUT = 0.4
TEST_SIZE = 0.2
SEEDS = range(20)
NJOBS = 4
BORUTA_ITER = 30


class QuantileNorm(BaseEstimator, TransformerMixin):
    """Quantile normalisation across samples: the reference is the mean of the sorted fitting rows."""
    def fit(self, X, y=None):
        Z = np.sort(np.asarray(X, np.float32), axis=1)
        self.ref_ = Z.mean(0); return self

    def transform(self, X):
        X = np.asarray(X, np.float32)
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            out[i] = self.ref_[np.argsort(np.argsort(X[i], kind="stable"), kind="stable")]
        return out


class Logit2(BaseEstimator, TransformerMixin):
    """beta -> M = log2(beta / (1 - beta)); a per-value transform, so it is never a leaking step."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        b = np.clip(np.asarray(X, np.float32), 1e-4, 1 - 1e-4)
        return np.log2(b / (1 - b))


class SdKeep(BaseEstimator, TransformerMixin):
    """Probes whose standard deviation over the fitting rows exceeds the cutoff."""
    def __init__(self, cut=SD_CUT, min_k=200):
        self.cut, self.min_k = cut, min_k

    def fit(self, X, y=None):
        s = np.asarray(X, np.float32).std(0, ddof=1)
        m = s > self.cut
        if m.sum() < self.min_k:
            m = np.zeros(len(s), bool); m[np.argsort(-s)[:self.min_k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]


class BorutaSelect(BaseEstimator, TransformerMixin):
    """boruta on the fitting rows, as in the paper's feature pre-selection; falls back to the top
    |t| probes if Boruta confirms none, so that a fold always has features."""
    def __init__(self, max_iter=BORUTA_ITER, n_estimators=100, random_state=0, min_k=10):
        self.max_iter, self.n_estimators, self.random_state, self.min_k = max_iter, n_estimators, random_state, min_k

    def fit(self, X, y):
        from boruta import BorutaPy
        X = np.asarray(X, np.float32); y = np.asarray(y)
        rf = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=5, n_jobs=1,
                                    class_weight="balanced", random_state=self.random_state)
        b = BorutaPy(rf, n_estimators=self.n_estimators, max_iter=self.max_iter,
                     random_state=self.random_state, verbose=0)
        b.fit(X, y)
        m = np.asarray(b.support_, bool)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            from scipy import stats
            a, c = X[y == np.unique(y)[0]], X[y == np.unique(y)[1]]
            t = np.nan_to_num(np.abs(stats.ttest_ind(a, c, equal_var=False).statistic))
            m = np.zeros(X.shape[1], bool); m[np.argsort(-t)[:self.min_k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, np.float32)[:, self.mask_]


def main():
    X = np.load(D / "beta_raw.npy")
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

    runs, timing = [], {}
    for seed in SEEDS:
        folds = [(tr, te) for tr, te in StratifiedShuffleSplit(
            1, test_size=TEST_SIZE, random_state=seed).split(np.arange(len(y)), strat)]
        for key, leaky in SETS.items():
            t0 = time.time()
            r = oof(pipe, X, y, folds, leaky, seed=seed, nested=False, n_jobs=1)
            timing[key] = round(time.time() - t0, 1)
            for name in ALIAS[key]:
                runs.append({**r, "condition": name, "seed": seed})
        base = np.column_stack([s5.Age.to_numpy(float), (s5.Sex == "M").to_numpy(float)])
        rd = oof(Pipe([], LogisticRegression(max_iter=5000, class_weight="balanced")),
                 base, y, folds, (), seed=seed, nested=False)
        runs.append({**rd, "condition": "D", "seed": seed})
        print(f"seed {seed} done; per-condition seconds {timing}", flush=True)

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
