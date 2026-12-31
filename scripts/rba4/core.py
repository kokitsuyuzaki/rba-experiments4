"""Paired evaluation of preprocessing fitted on all samples (A) versus on the outer training set (B).

A pipeline is an ordered list of Stage objects followed by an estimator. A *condition* is the set of stage names
that are fitted on all samples. Within every outer fold the stages are applied in order; a stage in that set is
fitted on all rows (and all labels), any other stage on the training rows only, and the fitted map is then applied
to every row. With all stages in the set this equals preprocessing the full matrix once before cross-validation;
with the empty set nothing learned from the held-out rows reaches the model.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable
import copy, inspect
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit, ShuffleSplit, GroupKFold

__all__ = ["Stage", "Pipe", "splits", "oof", "run_conditions", "transform_fold", "n_params"]

@dataclass
class Stage:
    """obj: transformer with fit(X, y)/transform(X); kind='resample': obj with fit_resample(X, y) (training rows only)."""
    name: str
    obj: Any
    kind: str = "transform"
    leak: str = ""          # L1..L5 label, for reporting

@dataclass
class Pipe:
    stages: list
    est: Any
    grid: dict = field(default_factory=dict)   # {"stage__param" or "est__param": [values]}
    scorer: Callable | None = None             # f(y_true, score) -> higher is better; needed when grid is used
    inner: Any = 5                             # inner CV: int, or a callable (y, seed) -> list of (train, test)

def set_params(pipe, params):
    p = copy.copy(pipe); p.stages = [Stage(s.name, clone(s.obj), s.kind, s.leak) for s in pipe.stages]; p.est = clone(pipe.est)
    for k, v in params.items():
        head, tail = k.split("__", 1)
        tgt = p.est if head == "est" else next(s.obj for s in p.stages if s.name == head)
        tgt.set_params(**{tail: v})
    return p

def splits(y, scheme="stratified", k=10, seed=0, groups=None, test_size=0.2):
    n = len(y); idx = np.arange(n)
    if scheme == "loo": it = LeaveOneOut().split(idx)
    elif scheme == "stratified": it = StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, y)
    elif scheme == "kfold": it = KFold(k, shuffle=True, random_state=seed).split(idx)
    elif scheme == "group": it = GroupKFold(k, shuffle=True, random_state=seed).split(idx, y, groups)
    elif scheme == "holdout": it = StratifiedShuffleSplit(1, test_size=test_size, random_state=seed).split(idx, y)
    elif scheme == "holdout_reg": it = ShuffleSplit(1, test_size=test_size, random_state=seed).split(idx)
    else: raise ValueError(scheme)
    return [(np.asarray(a), np.asarray(b)) for a, b in it]

def take(X, i): return X.iloc[i] if hasattr(X, "iloc") else X[i]

def seeded(obj, seed):
    o = clone(obj)
    if "random_state" in o.get_params(): o.set_params(random_state=seed)
    return o

def transform_fold(pipe, X, y, tr, te, leaky=frozenset(), seed=0):
    """Return Xtr, ytr, Xte and the fitted stages. Rows outside tr/te are only used by stages in `leaky`."""
    Z, fitted = X, []
    Xtr = ytr = None
    n = len(y); syn = None
    for s in pipe.stages:
        o = seeded(s.obj, seed)
        if s.kind == "transform":
            if syn is not None:   # stage placed after a resampler: act on the augmented training rows
                fit_X, fit_y = (np.vstack([np.asarray(Z), syn[0]]), np.concatenate([y, syn[1]])) if s.name in leaky else \
                               (np.vstack([np.asarray(take(Z, tr)), syn[0][syn[2]]]), np.concatenate([y[tr], syn[1][syn[2]]]))
                o.fit(fit_X, fit_y); Z = o.transform(np.asarray(Z))
                syn = (o.transform(syn[0]) if len(syn[0]) else np.empty((0, Z.shape[1])), syn[1], syn[2])
            else:
                if s.name in leaky: o.fit(Z, y)
                else: o.fit(take(Z, tr), y[tr])
                Z = o.transform(Z)
        else:   # resampler: must return the original rows first (imblearn over-samplers do)
            if s.name in leaky:
                Xr, yr = o.fit_resample(np.asarray(Z), y); m = n
                S, sy = np.asarray(Xr)[m:], np.asarray(yr)[m:]
                assert np.allclose(np.asarray(Xr)[:m].astype(float), np.asarray(Z).astype(float), equal_nan=True)
                # synthetic rows are divided at random like any other row; those falling in the test part are dropped
                keep = np.random.default_rng(seed + 7919).random(len(S)) >= len(te) / n
            else:
                Xr, yr = o.fit_resample(np.asarray(take(Z, tr)), y[tr]); m = len(tr)
                S, sy = np.asarray(Xr)[m:], np.asarray(yr)[m:]; keep = np.ones(len(S), bool)
            syn = (S, sy, keep)
        fitted.append((s.name, o))
    Xtr, ytr, Xte = take(Z, tr), y[tr], take(Z, te)
    if syn is not None:
        Xtr = np.vstack([np.asarray(Xtr), syn[0][syn[2]]]); ytr = np.concatenate([ytr, syn[1][syn[2]]])
    return Xtr, ytr, Xte, fitted

def score_of(est, X):
    """Continuous score (binary: P(class 1); multiclass: matrix) and hard prediction."""
    pred = est.predict(X)
    if hasattr(est, "predict_proba"):
        try:
            p = est.predict_proba(X); return (p[:, 1] if p.shape[1] == 2 else p), pred
        except (AttributeError, NotImplementedError): pass
    if hasattr(est, "decision_function"): return est.decision_function(X), pred
    return pred, pred

def fit_predict(pipe, X, y, tr, te, leaky, seed):
    Xtr, ytr, Xte, fitted = transform_fold(pipe, X, y, tr, te, leaky, seed)
    e = seeded(pipe.est, seed); e.fit(Xtr, ytr)
    s, p = score_of(e, Xte)
    return s, p, fitted

def configs(grid): return [dict(zip(grid, v)) for v in product(*grid.values())] if grid else [{}]

def inner_splits(pipe, y, seed):
    if callable(pipe.inner): return pipe.inner(y, seed)
    lab = np.asarray(y); disc = lab.dtype.kind in "OUSbi" and len(np.unique(lab)) < max(20, len(lab) // 5)
    k = min(pipe.inner, np.unique(lab, return_counts=True)[1].min()) if disc else pipe.inner
    return splits(lab, "stratified" if disc else "kfold", max(2, int(k)), seed)

def tune(pipe, X, y, tr, leaky, seed):
    """Inner CV on the training rows. Leaky stages still see all rows (their outer-level leak is kept)."""
    cs = configs(pipe.grid)
    if len(cs) == 1: return cs[0]
    inn, best = inner_splits(pipe, y[tr], seed), (-np.inf, None)
    for c in cs:
        p = set_params(pipe, c); ys, ss = [], []
        for a, b in inn:
            s, _, _ = fit_predict(p, X, y, tr[a], tr[b], leaky, seed); ys.append(y[tr[b]]); ss.append(s)
        v = pipe.scorer(np.concatenate(ys), np.concatenate(ss))
        if v > best[0]: best = (v, c)
    return best[1]

def one_fold(pipe, X, y, tr, te, leaky, seed, nested):
    assert not set(tr) & set(te)
    c = tune(pipe, X, y, tr, leaky, seed) if nested else {}
    s, p, fitted = fit_predict(set_params(pipe, c), X, y, tr, te, leaky, seed)
    sel = [np.flatnonzero(o.get_support()) for _, o in fitted if hasattr(o, "get_support")]
    return te, s, p, c, (sel[-1] if sel else None)

def oof(pipe, X, y, folds, leaky=(), seed=0, nested=True, n_jobs=1):
    """Out-of-fold predictions. nested=False with a grid reproduces selection on the reporting CV (L6)."""
    y = np.asarray(y); leaky = frozenset(leaky); unknown = leaky - {s.name for s in pipe.stages} - {"tuning"}
    assert not unknown, unknown
    def run(p, nst):
        r = Parallel(n_jobs)(delayed(one_fold)(p, X, y, tr, te, leaky, seed, nst) for tr, te in folds)
        i = np.concatenate([a[0] for a in r]); S = np.concatenate([np.asarray(a[1]) for a in r]); H = np.concatenate([a[2] for a in r])
        f = np.concatenate([[k] * len(a[0]) for k, a in enumerate(r)])
        return dict(index=i, y=y[i], score=S, pred=H, fold=f, params=[a[3] for a in r], selected=[a[4] for a in r])
    if pipe.grid and ("tuning" in leaky or not nested):
        best = None
        for c in configs(pipe.grid):
            r = run(set_params(copy.copy(pipe), c), False); v = pipe.scorer(r["y"], r["score"])
            if best is None or v > best[0]: r["params"] = [c] * len(folds); best = (v, r)
        return best[1]
    return run(pipe, True)

def run_conditions(pipe, X, y, scheme, k=10, seeds=range(20), groups=None, test_size=0.2, extra=None, n_jobs=16):
    """A, B, and for several leaking stages C_<stage> (only it corrected) and K_<stage> (only it leaking)."""
    names = [s.name for s in pipe.stages if s.leak] + (["tuning"] if pipe.grid else [])
    conds = {"A": set(names), "B": set()}
    if len(names) > 1:
        for s in names: conds[f"C_{s}"] = set(names) - {s}; conds[f"K_{s}"] = {s}
    conds.update(extra or {})
    def job(c, seed):
        r = oof(pipe, X, y, splits(np.asarray(y), scheme, k, seed, groups, test_size), conds[c], seed)
        return {**r, "condition": c, "seed": seed}
    return Parallel(n_jobs)(delayed(job)(c, s) for s in seeds for c in conds)

def n_params(sel): return [len(s) for s in sel if s is not None]
