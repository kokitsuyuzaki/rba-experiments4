"""P0172: the conditions of docs/analysis_plan.md cannot be run for this paper.

The step under test is ComBat harmonisation of the spatially constrained ICA features (and, from the released
code, a global LDA/PCA on top of it). Its input - the per-subject ICA feature vector before harmonisation - is
not published and cannot be regenerated here. `prepare.py` records the probe; this script states the reason
code, repeats the structural finding that replaces the measurement, and deliberately writes no metrics file so
that the aggregation in scripts/statistics/aggregate.py counts the study as attempted-without-results.

usage: PYTHONPATH=scripts python studies/P0172/run.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import ComBat

OUT = Path(__file__).parent


def released_order_demo(seeds=range(5), n=996, p=28, n_sites=11):
    """What the released order of operations yields on data that carries no class signal whatsoever.

    This is NOT a reproduction of the paper, and it is none of the conditions of the plan: no real sample is
    involved, and nothing here is compared with the paper's reported performance. Its only purpose is to show
    that the two mechanisms recorded in meta.yaml are real rather than asserted, since the real input matrix is
    not public:
      (1) ComBat with the diagnosis in the design matrix (doCombat.m:253), and
      (2) `LDA(...).fit_transform(X, y)` on all rows followed by LeaveOneOut
          (svc3_PL_code_iterations.py:52, 68),
    applied to pure noise with site shifts and scales but no difference between the classes.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.model_selection import LeaveOneOut, cross_val_score

    def loo_acc(F, y):
        return float(cross_val_score(SVC(C=1, class_weight="balanced"), F, y, cv=LeaveOneOut(),
                                     n_jobs=8).mean())

    res = {k: [] for k in ("combat_no_label", "combat_with_label", "released_lda_pca_loo", "honest_loo")}
    for s in seeds:
        rng = np.random.default_rng(s)
        site = np.repeat(np.arange(n_sites), n // n_sites + 1)[:n].astype(float)
        y = rng.integers(0, 2, n).astype(float)
        shift = rng.normal(0, 1.0, (n_sites, p)); scale = np.exp(rng.normal(0, 0.4, (n_sites, p)))
        Draw = rng.normal(0, 1, (n, p)) * scale[site.astype(int)] + shift[site.astype(int)]
        with_label = np.hstack([site[:, None], y[:, None], Draw])
        without = np.hstack([site[:, None], Draw])
        A = ComBat(n_cov=1).fit(with_label).transform(with_label)     # label in the design, fitted on all rows
        B = ComBat(n_cov=0).fit(without).transform(without)           # age/sex only, still fitted on all rows
        res["combat_no_label"].append(loo_acc(StandardScaler().fit_transform(B), y))
        res["combat_with_label"].append(loo_acc(StandardScaler().fit_transform(A), y))
        # the released order: LDA on all rows with all labels, scale, PCA to one component, then LeaveOneOut
        Z = LDA(n_components=None).fit_transform(A + rng.normal(0, 1, A.shape), y)
        Z = PCA(n_components=1).fit_transform(StandardScaler().fit_transform(Z))
        res["released_lda_pca_loo"].append(loo_acc(Z, y))
        # the same classifier with nothing fitted outside the fold
        res["honest_loo"].append(loo_acc(A, y))
    return {"n": n, "p": p, "n_sites": n_sites, "seeds": len(list(seeds)),
            "note": "synthetic features with site shift and scale but no class difference; chance accuracy 0.5",
            **{k: {"mean": round(float(np.mean(v)), 4), "min": round(float(np.min(v)), 4),
                   "max": round(float(np.max(v)), 4)} for k, v in res.items()}}


def main():
    av = json.loads((OUT / "availability.json").read_text()) if (OUT / "availability.json").exists() else {}
    out = {
        "study_id": "P0172",
        "conditions_run": [],
        "reason_code": "RAW_MISSING",
        "secondary_reason_codes": ["ENV_FAIL", "COMPUTE"],
        "published_value": {"metric": "accuracy", "value": 0.8323,
                            "quote": "For combined sites, the VSN achieved the highest performance "
                                     "(ACC: 83.23%, AUC: 87.90%, SP: 84.74%, SN: 81.42%)."},
        "why_not_run": (av.get("verdict") or {}).get("why", []),
        "structural_findings": [
            "ComBat is fitted on all 996 subjects before cross-validation (paper, Methods 2.5).",
            "The released ComBat script puts the diagnosis label of all subjects into the design matrix "
            "(doCombat.m:253), which the paper's Methods does not say and which makes the harmonisation a "
            "supervised step.",
            "The released SVM scripts fit the LDA (with all labels), the StandardScaler and the PCA on all rows "
            "and only then start LeaveOneOut, contradicting 'PCA was only applied to training folds (not to "
            "test data) to avoid data leakage' in Methods 2.6.",
            "The released scripts report the maximum over 100 repetitions, and sweep the PCA retained variance "
            "over 99 settings, rather than reporting a single pre-specified configuration.",
            "The released scripts split with LeaveOneOut over pooled subjects, not leave-one-site-out as the "
            "text describes.",
        ],
        "released_order_on_null_data": released_order_demo(),
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("\nNo results/reproduction/P0172_metrics.tsv is written: no condition could be evaluated.")


if __name__ == "__main__":
    main()
