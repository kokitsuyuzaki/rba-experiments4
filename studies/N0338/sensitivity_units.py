"""N0338: what the undeclared unit of the deposited gaze signal does to the reconstruction.

The paper's segmentation threshold is given in degrees of visual angle -- "a fixation state is detected when
the gaze position remains within a dispersion of 0.5 degrees" -- but the deposited recordings carry no unit
and the figshare item does not state one.  Reading the numbers as degrees gives 0.5, which is what
prepare.py does and what every condition in run.py is built on, because the plan forbids adjusting an
unstated setting to approach the published value.  The deposit's own geometry argues the unit is finer than
a degree: a line of text spans about 240 units, successive fixation plateaus step by 16 to 20 units, and the
sample-to-sample distance inside a plateau is about 1 unit, so a 0.5-unit dispersion is near the noise
floor and the reading would make a text line 240 degrees wide.

This script rebuilds the 168 features at four readings of the threshold and reports, for each, the
event counts the segmentation produces and the accuracy-versus-feature-count curve.  It is a sensitivity
and not a condition: no number from it feeds the A/B comparison or the reproduction verdict.

  PYTHONPATH=scripts python studies/N0338/sensitivity_units.py   ->  studies/N0338/sensitivity_units.json
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
import prepare as PREP                                     # noqa: E402
from pipeline import rfe_ranking                           # noqa: E402
from rba4 import splits                                    # noqa: E402

THRESHOLDS = [0.5, 2.0, 5.0, 10.0]
REPS = 5
N_FOLDS = 10


def build(threshold):
    """prepare.py's feature build, at another reading of the dispersion threshold."""
    PREP.DISPERSION_DEG = threshold
    z = zipfile.ZipFile(PREP.RAW)
    members = sorted(m for m in z.namelist() if m.endswith("A1R.txt"))
    ids = [m.split("/")[1] for m in members]
    y = np.array(["HR" if i[-1] in "12" else "LR" for i in ids])
    X, counts = [], []
    for m in members:
        f, c = PREP.features_of(PREP.read_recording(z, m))
        X.append(f)
        counts.append(c)
    return np.array(X, float), y, counts


def curve(X, y, reps=REPS, n_jobs=12):
    acc = np.zeros(X.shape[1])
    for seed in range(reps):
        folds = splits(y, "stratified", N_FOLDS, seed)

        def one(tr, te):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            rank = rfe_ranking(Xtr, y[tr])
            return te, np.array([SVC(kernel="linear").fit(Xtr[:, rank[:k]], y[tr]).predict(Xte[:, rank[:k]])
                                 for k in range(1, X.shape[1] + 1)])

        pred = np.empty((X.shape[1], len(y)), dtype=object)
        for te, P in Parallel(n_jobs)(delayed(one)(tr, te) for tr, te in folds):
            pred[:, te] = P
        acc += (pred == y[None, :]).mean(1)
    return acc / reps


if __name__ == "__main__":
    out = {"note": __doc__.strip().split("\n\n")[1], "reps": REPS, "readings": {}}
    for th in THRESHOLDS:
        X, y, counts = build(th)
        per = lambda k: float(np.mean([c[k] for c in counts]))
        sacc = per("progressive_saccade") + per("regressive_saccade")
        a = curve(X, y)
        out["readings"][str(th)] = dict(
            dispersion=th, n_subjects=int(len(y)),
            saccades_per_subject=sacc, fixations_per_subject=per("progressive_fixation") + per("regressive_fixation"),
            regressive_share=float(per("regressive_saccade") / sacc) if sacc else None,
            transients_per_subject=per("transient"),
            max_accuracy=float(a.max()), argmax_n_features=int(np.argmax(a)) + 1,
            accuracy_at_168=float(a[-1]), mean_accuracy_over_sizes=float(a.mean()))
        print(json.dumps(out["readings"][str(th)]), flush=True)
    (ROOT / "studies/N0338/sensitivity_units.json").write_text(json.dumps(out, indent=1))
