"""N0124: the fitted steps, the patient-level fold design and the paper's patient-level metric.

The audited order of operations, from Materials and methods > Classification models:

    "Prior to model training, all Raman spectra underwent pre-processing that included scaling,
     centering, and dimension reduction using principal component analysis (PCA) to the first
     100 principal components."

Two fitted stages, kept separate so that one can be corrected without the other:
  `scale`  channel-wise centering and scaling (mean and standard deviation per wavenumber)
  `pca`    the first 100 principal components, with out-of-sample extension by projection

Everything upstream in the deposited matrix (quality control, cosmic-ray correction, polyline
baseline subtraction, per-spectrum area normalisation, interpolation onto the common axis)
acts on one spectrum at a time and is never refitted.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

CACHE = Path("/data/rba4/processed/N0124/cache")
N_ALL = 115129  # every spectrum in the deposited database

__all__ = [
    "Standardize", "PCA100", "AlgoChoice", "make_folds", "patient_level",
    "fingerprint", "N_ALL",
]


def fingerprint(X: np.ndarray) -> str:
    """Cheap, collision-safe-enough identity for a set of fitting rows.

    Only used to reuse the one expensive fit that never changes: the all-spectra fit, whose
    fitting rows are the same 115,129 spectra in every fold of every condition.
    """
    X = np.asarray(X, dtype=np.float32)
    s = np.array([X.shape[0], X.shape[1], float(X.sum()), float((X.astype(np.float64) ** 2).sum()),
                  float(X[0].sum()), float(X[-1].sum())], dtype=np.float64)
    return hashlib.sha256(s.tobytes()).hexdigest()[:24]


def _cached(tag: str, X: np.ndarray, build):
    """Persist a fit only when it is the all-spectra fit; recompute anything fold-specific."""
    if X.shape[0] != N_ALL:
        return build()
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}_{fingerprint(X)}.npz"
    if f.exists():
        with np.load(f) as z:
            return tuple(z[k] for k in sorted(z.files))
    out = build()
    tmp = f.parent / f"{f.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:  # np.savez would append a second .npz to the name
        np.savez(fh, **{f"a{i}": v for i, v in enumerate(out)})
    tmp.replace(f)
    return out


class Standardize(BaseEstimator, TransformerMixin):
    """Channel-wise centering and scaling; the paper's 'scaling, centering'."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        mu, sd = _cached("scale", X, lambda: (X.mean(0), X.std(0, ddof=1)))
        self.mu_ = np.asarray(mu, np.float32)
        self.sd_ = np.where(np.asarray(sd, np.float32) > 0, sd, 1).astype(np.float32)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_


class PCA100(BaseEstimator, TransformerMixin):
    """The first `n_components` principal components. A held-out spectrum enters the training
    space by projection onto the fitted basis, which is the honest out-of-sample extension for
    PCA (identical to what the authors do, except for which spectra defined the basis)."""

    def __init__(self, n_components: int = 100):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        k = self.n_components

        def build():
            mu = X.mean(0)
            _, d, vt = np.linalg.svd(X - mu, full_matrices=False)
            v = vt[:k]
            # deterministic sign, as rba4.steps.ProjPCA does
            v = v * np.sign(v[np.arange(len(v)), np.abs(v).argmax(1)])[:, None]
            return mu, v.T, d[:k]

        mu, V, d = _cached(f"pca{k}", X, build)
        self.mu_, self.V_, self.sv_ = np.asarray(mu, np.float32), np.asarray(V, np.float32), np.asarray(d)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float32) - self.mu_) @ self.V_


class AlgoChoice(BaseEstimator, ClassifierMixin):
    """One of the four algorithms the paper compared, selectable by a single parameter so that
    the choice itself can be made a tuned step (condition `tuning`).

    "Four algorithms, namely, LDA, support vector machine (SVM), kNN (k-nearest neighbor) and
     LR (logistic regression), were employed to compare the model performance."
    Hyperparameters are not stated, so library defaults are used (plan section 11).
    """

    MAKE = {
        "lda": lambda: LinearDiscriminantAnalysis(),
        "svm": lambda: SVC(),
        "knn": lambda: KNeighborsClassifier(),
        "lr": lambda: LogisticRegression(max_iter=1000),
    }

    def __init__(self, which: str = "lda"):
        self.which = which

    def fit(self, X, y):
        self.est_ = self.MAKE[self.which]()
        self.est_.fit(np.asarray(X, np.float32), y)
        self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(np.asarray(X, np.float32))

    def predict_proba(self, X):
        if hasattr(self.est_, "predict_proba"):
            return self.est_.predict_proba(np.asarray(X, np.float32))
        raise AttributeError("no predict_proba")

    def decision_function(self, X):
        return self.est_.decision_function(np.asarray(X, np.float32))


# --------------------------------------------------------------------------------------- folds

def make_folds(strain, species, seed, n_folds=10, per_species=2, n_train=200, n_test=50):
    """The paper's patient-level design.

    "For each fold, 14 patient' isolates were assigned to the test set with 2 patients per each
     species, and the remaining 80 patients were assigned to the train set. The classification
     model was trained on 80 train set patients with randomly sampled 200 spectra per patient.
     After model training, randomly sampled 50 spectra from the 14 test set patients were
     predicted."

    Returns (folds, test_strains): folds is a list of (train_rows, test_rows) index arrays into
    the full spectrum matrix; test_strains[f] lists the strains held out in fold f.

    Every strain is held out at least once per repetition, as the paper requires ("so that all
    patients have entered the train or test set for at least once"). Each species has 13 or 14
    strains but 10 x 2 = 20 test slots, so its strains are drawn as a shuffled cycle: every
    strain appears once and the surplus slots repeat strains from the front of the same shuffle.
    """
    rng = np.random.default_rng(seed)
    strain = np.asarray(strain)
    species = np.asarray(species)
    strains = np.unique(strain)
    sp_of = {s: species[strain == s][0] for s in strains}
    rows_of = {s: np.flatnonzero(strain == s) for s in strains}

    need = n_folds * per_species
    slots = {}
    for sp in np.unique(species):
        pool = np.array(sorted(s for s in strains if sp_of[s] == sp))
        order = list(rng.permutation(pool))
        assert len(order) <= need, "more strains of one species than test slots"
        seq = order[:need] + [None] * max(0, need - len(order))
        used = {s: 1 for s in order[:need]}
        for i in range(len(order), need):
            f = i // per_species
            taken = {seq[j] for j in range(f * per_species, (f + 1) * per_species) if seq[j] is not None}
            cand = [s for s in order if s not in taken]
            least = min(used[s] for s in cand)
            cand = [s for s in cand if used[s] == least]
            pick = cand[int(rng.integers(len(cand)))]
            seq[i] = pick
            used[pick] += 1
        slots[sp] = seq

    folds, test_strains = [], []
    for f in range(n_folds):
        te_s = [slots[sp][f * per_species + j] for sp in sorted(slots) for j in range(per_species)]
        assert len(te_s) == len(set(te_s)) == len(slots) * per_species, te_s
        te_set = set(te_s)
        tr_s = [s for s in strains if s not in te_set]
        te = np.concatenate([rng.choice(rows_of[s], min(n_test, len(rows_of[s])), replace=False) for s in te_s])
        tr = np.concatenate([rng.choice(rows_of[s], min(n_train, len(rows_of[s])), replace=False) for s in tr_s])
        assert not (set(tr.tolist()) & set(te.tolist()))
        folds.append((np.sort(tr), np.sort(te)))
        test_strains.append(list(te_s))
    seen = {s for ts in test_strains for s in ts}
    assert seen == set(strains), f"{len(seen)} of {len(strains)} strains held out"
    return folds, test_strains


# ------------------------------------------------------------------------------- patient level

def patient_level(pred, truth, group, seed=0, block=5, need=3, cap=15):
    """The paper's optimization feedback loop, applied to one fold's predictions.

    "For each resampling, 5 predictions were randomly selected for each patient. For patient-level
     accuracies calculation, if the maximum frequency of any one class is larger than or equal to
     3, the final diagnosis will be given via majority vote. If the maximum frequency is less than
     3, another 5 spectra will be pooled from the test set database and predicted again. The loop
     continues until the condition of maximum frequency is satisfied."

    and from Results: "With a minimum of 5 spectra and a maximum of 15 spectra per patients'
    isolates, we achieved perfect identification of all 7 species with 100% accuracies".

    Assumptions, recorded as such: the frequency is counted over the pooled spectra (the text says
    "pooled"); `cap` spectra is the ceiling the Results report, and a patient still unresolved at
    the ceiling is decided by the most frequent class with the first such class winning ties.
    Returns (calls, used, unresolved): one decision per patient, the number of spectra it needed,
    and whether the max(freq) >= 3 condition was still unmet at the ceiling.
    """
    rng = np.random.default_rng(seed)
    pred, truth, group = np.asarray(pred), np.asarray(truth), np.asarray(group)
    calls, used, unresolved, labels = [], [], [], []
    for g in dict.fromkeys(group.tolist()):
        i = np.flatnonzero(group == g)
        order = rng.permutation(i)
        n, dec, un = 0, None, True
        while n < len(order):
            n = min(n + block, len(order))
            vals, cnt = np.unique(pred[order[:n]], return_counts=True)
            if cnt.max() >= need:
                dec, un = vals[cnt.argmax()], False
                break
            if n >= cap:
                dec = vals[cnt.argmax()]
                break
        if dec is None:  # fewer predictions available than one block
            vals, cnt = np.unique(pred[order], return_counts=True)
            dec = vals[cnt.argmax()]
        calls.append(dec)
        used.append(n)
        unresolved.append(un)
        labels.append(truth[i][0])
    return np.array(calls), np.array(labels), np.array(used), np.array(unresolved)
