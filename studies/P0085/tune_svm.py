"""Rerun, once, the paper's in-pipeline SVM search (Section 2.6.3) and fix the result for every condition.

The released script tunes the SVM with a 50-trial Optuna TPE run on the training partition of outer fold 1
of the ComBat-harmonised, SHAP-selected matrix, and then uses the chosen C/kernel/gamma unchanged in all
five folds, exactly as it uses the hand-transferred BEST_PARAMS of the other four learners. Re-running the
search inside every fold would give condition B a different search budget from condition A, which the
analysis plan forbids, so the published protocol is reproduced once here and the result is held fixed.

Writes studies/P0085/svm_params.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
import optuna                                                              # noqa: E402
from sklearn.metrics import f1_score                                       # noqa: E402
from sklearn.model_selection import StratifiedKFold                        # noqa: E402
from sklearn.preprocessing import StandardScaler                           # noqa: E402
from sklearn.svm import SVC                                                # noqa: E402
from imblearn.over_sampling import SMOTE                                   # noqa: E402
from rba4 import splits                                                    # noqa: E402
from pipeline import RANDOM_STATE, SMOTE_K, INNER_FOLDS, Impute, ComBatKeep, VarTop, ShapSelect  # noqa: E402

D = Path("/data/rba4/processed/P0085")


def main(n_jobs=16):
    X = pd.read_pickle(D / "expr_raw.pkl")
    meta = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0)
    y = np.unique(meta.label.values, return_inverse=True)[1]               # EGFR=0, KRAS=1, TN=2
    M = np.column_stack([pd.Categorical(meta.batch.values).codes.astype(float), X.values])

    # the paper's preprocessing: all four steps on the pooled cohort
    M = Impute().fit(M).transform(M)
    M = ComBatKeep().fit(M).transform(M)
    M = VarTop(2000).fit(M).transform(M)
    M = ComBatKeep().fit(M).transform(M)[:, 1:]

    tr0, te0 = splits(y, "stratified", 5, RANDOM_STATE)[0]                 # the released outer fold 1
    sel = ShapSelect(500, random_state=RANDOM_STATE, n_jobs=n_jobs).fit(M[tr0], y[tr0])
    Xtr = StandardScaler().fit_transform(sel.transform(M[tr0]))
    ytr = y[tr0]

    def objective(trial):
        C = trial.suggest_float("C", 0.01, 100.0, log=True)
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
        gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
        m = SVC(C=C, kernel=kernel, gamma=gamma, probability=True, class_weight="balanced",
                random_state=RANDOM_STATE)
        scores = []
        for a, b in StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(Xtr, ytr):
            k = min(SMOTE_K, int(np.bincount(ytr[a]).min()) - 1)
            Xa, ya = SMOTE(random_state=RANDOM_STATE, k_neighbors=k).fit_resample(Xtr[a], ytr[a])
            m.fit(Xa, ya)
            scores.append(f1_score(ytr[b], m.predict(Xtr[b]), average="macro", zero_division=0))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=50, show_progress_bar=False)
    out = dict(params=study.best_params, inner_cv_f1_macro=float(study.best_value),
               n_trials=50, fold="outer fold 1 of StratifiedKFold(5, shuffle=True, random_state=42)",
               n_train=int(len(tr0)), n_genes=500)
    (ROOT / "studies/P0085/svm_params.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
