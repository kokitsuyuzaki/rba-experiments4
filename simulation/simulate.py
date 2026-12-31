"""How large is the gap between fitting preprocessing on all samples and fitting it inside the folds?

Each setting draws a Gaussian design with an exchangeable correlation, a fraction of informative features, and a
class balance; the same draw is then evaluated twice with identical folds and seeds, once with the step fitted on
all samples (A) and once inside each outer training set (B). A null setting, where no feature carries signal, is the
positive control for selection bias: there, any performance above chance in A comes from the held-out labels.
"""
import os, sys
from itertools import product
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from rba4 import Pipe, Stage, Select, ProjPCA, ProjNMF, Oversample, oof, splits, evaluate, welch_p

EFFECT = dict(null=0.0, weak=0.2, medium=0.5, strong=1.0)

def draw(n, p, signal, balance, rho, n_informative, rng):
    y = (rng.random(n) < balance).astype(int)
    if y.sum() < 4 or (1 - y).sum() < 4: y[:4], y[-4:] = 0, 1
    Z = rng.normal(size=(n, p))
    X = np.sqrt(1 - rho) * Z + np.sqrt(rho) * rng.normal(size=(n, 1)) if rho else Z
    d = np.zeros(p); d[:n_informative] = EFFECT[signal]
    return X + y[:, None] * d, y

class AdaptiveSMOTE(Oversample):
    """SMOTE with the neighbourhood reduced to what the minority class in the fitted rows allows."""
    def fit_resample(self, X, y):
        m = int(np.unique(y, return_counts=True)[1].min())
        self.sampler = SMOTE(k_neighbors=max(1, min(3, m - 1)), random_state=self.random_state)
        return super().fit_resample(X, y)

def pipeline(kind, k_select, seed):
    if kind == "none": return Pipe([], LogisticRegression(max_iter=2000)), "-"
    if kind == "selection_ttest": return Pipe([Stage("s", Select(welch_p, k=k_select), leak="L1")], LogisticRegression(max_iter=2000)), "L1"
    if kind == "selection_rf": return Pipe([Stage("s", Select(welch_p, k=k_select), leak="L1")], RandomForestClassifier(200, random_state=seed, n_jobs=1)), "L1"
    if kind == "standardise": return Pipe([Stage("s", StandardScaler(), leak="L2")], LogisticRegression(max_iter=2000)), "L2"
    if kind == "minmax": return Pipe([Stage("s", MinMaxScaler(), leak="L2")], LogisticRegression(max_iter=2000)), "L2"
    if kind == "impute": return Pipe([Stage("s", SimpleImputer(strategy="mean"), leak="L2")], LogisticRegression(max_iter=2000)), "L2"
    if kind == "pca": return Pipe([Stage("s", ProjPCA(10), leak="L3")], LogisticRegression(max_iter=2000)), "L3"
    if kind == "nmf": return Pipe([Stage("s", ProjNMF(10, 200, seed), leak="L3")], LogisticRegression(max_iter=2000)), "L3"
    if kind == "smote": return Pipe([Stage("s", AdaptiveSMOTE(random_state=seed), "resample", leak="L5")], LogisticRegression(max_iter=2000)), "L5"
    if kind == "oversample": return Pipe([Stage("s", Oversample(random_state=seed), "resample", leak="L5")], LogisticRegression(max_iter=2000)), "L5"
    raise ValueError(kind)

def one(kind, n, p, signal, balance, rho, n_informative, k_select, rep):
    if round(n * min(balance, 1 - balance)) < 5: return []      # fewer than one minority sample per fold
    rng = np.random.default_rng(hash((n, p, signal, balance, rho, n_informative, rep)) % 2**32)
    X, y = draw(n, p, signal, balance, rho, n_informative, rng)
    if kind in ("nmf", "minmax"): X = X - X.min()
    if kind == "impute":
        X = X.copy(); m = rng.random(X.shape) < 0.1; X[m] = np.nan
    pipe, leak = pipeline(kind, k_select, rep)
    folds = splits(y, "stratified", 5, rep)
    out = []
    for cond, leaky in (("A", [s.name for s in pipe.stages]), ("B", [])):
        r = oof(pipe, X, y, folds, leaky, seed=rep, nested=False)
        e = evaluate(r["y"], r["score"], r["pred"])
        out.append(dict(kind=kind, leak=leak, n=n, p=p, signal=signal, balance=balance, rho=rho,
                        n_informative=n_informative, k_select=k_select, rep=rep, condition=cond,
                        auroc=e["auroc"], accuracy=e["accuracy"], balanced_accuracy=e["balanced_accuracy"]))
    return out

BASE = dict(n=100, p=1000, signal="medium", balance=0.5, rho=0.0, n_informative=20, k_select=10)
KINDS = ["none", "selection_ttest", "selection_rf", "standardise", "minmax", "impute", "pca", "nmf", "smote", "oversample"]

def settings(reps):
    jobs, seen = [], set()
    def add(kind, **kw):
        s = {**BASE, **kw}; key = (kind, *s.values())
        if key in seen: return
        seen.add(key)
        jobs.extend((kind, s["n"], s["p"], s["signal"], s["balance"], s["rho"], s["n_informative"], s["k_select"], r) for r in range(reps))
    for kind in KINDS:
        add(kind)
        for v in (20, 50, 200, 500): add(kind, n=v)
        for v in (100, 10000): add(kind, p=v)
        for v in ("null", "weak", "strong"): add(kind, signal=v)
        for v in (0.2, 0.05): add(kind, balance=v)
        for v in (0.3, 0.7): add(kind, rho=v)
        if kind.startswith("selection"):
            for v in (5, 50, 100): add(kind, k_select=v)
            for v in (0, 5, 100): add(kind, n_informative=v, signal="medium" if v else "null")
    # the interaction that matters most for selection bias: sample size against dimension, with no signal at all
    for kind in ("selection_ttest", "pca"):
        for n, p in product((20, 50, 100, 200), (100, 1000, 10000)): add(kind, n=n, p=p, signal="null", n_informative=0)
    return jobs

def main():
    reps = int(os.environ.get("SIM_REPS", "100"))
    jobs = settings(reps)
    print("settings:", len({j[:-1] for j in jobs}), "runs:", len(jobs), flush=True)
    res = Parallel(int(os.environ.get("SIM_JOBS", "30")), verbose=2, batch_size=8)(delayed(one)(*j) for j in jobs)
    df = pd.DataFrame([r for g in res for r in g])
    out = ROOT / "results/tables"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "simulation_runs.tsv.gz", sep="\t", index=False, float_format="%.6g")
    key = [c for c in df.columns if c not in ("condition", "rep", "auroc", "accuracy", "balanced_accuracy")]
    w = df.pivot_table(index=key + ["rep"], columns="condition", values="auroc").reset_index()
    w["delta"] = w["A"] - w["B"]
    g = w.groupby(key).agg(A=("A", "mean"), B=("B", "mean"), delta=("delta", "mean"),
                           delta_lo=("delta", lambda v: np.quantile(v, .025)), delta_hi=("delta", lambda v: np.quantile(v, .975)),
                           reps=("delta", "size")).reset_index()
    g.to_csv(out / "simulation_summary.tsv", sep="\t", index=False, float_format="%.5g")
    print(g[(g.signal == "null") & (g.n_informative == 0)].sort_values("delta", ascending=False).head(12).to_string(index=False))
main()
