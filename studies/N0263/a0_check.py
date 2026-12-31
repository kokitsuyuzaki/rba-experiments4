"""N0263 condition A0 - the authors' own model against their own Supplementary Table 2.

No C-index is printed anywhere in the article, so there is no performance number to reproduce.  What
Supplementary Table 2 does give is the eight genes of the final IRS with two columns, a
"Cox_Coefficient" and a "SuperPC importance score", which correspond to the two stages of the
combination the paper selected: StepCox[both] fits the Cox coefficients, SuperPC scores the genes.
Each column is therefore compared with the stage that produces it:

    published Cox_Coefficient        <->  StepCox[both] coefficients fitted on TCGA
    published SuperPC importance     <->  the univariate Cox score SuperPC ranks genes by

Run: PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0263/a0_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from coxfast import cindex, score_test                 # noqa: E402
from pipeline import StepCox, SuperPC                  # noqa: E402

PROC = Path("/data/rba4/processed/N0263")


def main():
    X = np.load(PROC / "X.npy").astype(float)
    genes = (PROC / "genes.txt").read_text().split()
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    sig = pd.read_csv(PROC / "published_signature.tsv", sep="\t")

    have = [g for g in sig.gene if g in set(genes)]
    cols = [genes.index(g) for g in have]
    Xs = X[:, cols]
    time_ = s["OS.time"].values.astype(float)
    event = s["OS"].values.astype(int)
    tr = np.flatnonzero((s.cohort == "TCGA").values)
    cohorts = list(pd.unique(s.cohort))

    pub_coef = dict(zip(sig.gene, sig.cox_coef.astype(float)))
    pub_imp = dict(zip(sig.gene, sig.superpc_importance.astype(float)))

    out = {"genes_present": have, "n_present": len(have)}

    # --- stage 1: StepCox[both] on the authors' eight genes, fitted on TCGA
    sc = StepCox("both").fit(Xs[tr], time_[tr], event[tr])
    kept = [have[i] for i in sc.support()]
    mine_coef = {g: float(c) for g, c in zip(have, sc.coef_)}
    both = [g for g in have if g in pub_coef]
    a = np.array([mine_coef[g] for g in both])
    b = np.array([pub_coef[g] for g in both])
    out["stage1_stepcox"] = {
        "genes_retained": kept,
        "n_retained": len(kept),
        "retains_all_eight": len(kept) == len(have),
        "my_coefficients": {g: round(mine_coef[g], 6) for g in both},
        "published_coefficients": {g: round(pub_coef[g], 6) for g in both},
        "pearson": round(float(np.corrcoef(a, b)[0, 1]), 4),
        "spearman": round(float(stats.spearmanr(a, b).statistic), 4),
        "sign_agreement": round(float(np.mean(np.sign(a) == np.sign(b))), 4),
        "n_sign_agree": int(np.sum(np.sign(a) == np.sign(b))),
    }

    # --- stage 2: the univariate Cox score SuperPC ranks by, against the published importance
    z, _ = score_test(Xs[tr], time_[tr], event[tr])
    mine_imp = {g: float(abs(v)) for g, v in zip(have, z)}
    ai = np.array([mine_imp[g] for g in both])
    bi = np.array([pub_imp[g] for g in both])
    out["stage2_superpc_importance"] = {
        "my_scores": {g: round(mine_imp[g], 4) for g in both},
        "published_scores": {g: round(pub_imp[g], 4) for g in both},
        "pearson": round(float(np.corrcoef(ai, bi)[0, 1]), 4),
        "spearman": round(float(stats.spearmanr(ai, bi).statistic), 4),
        "my_rank_order": [g for g in sorted(both, key=lambda g: -mine_imp[g])],
        "published_rank_order": [g for g in sorted(both, key=lambda g: -pub_imp[g])],
    }

    # --- the whole combination, fitted on TCGA, scored in every cohort
    sp = SuperPC(random_state=0).fit(Xs[tr][:, sc.support()], time_[tr], event[tr])
    risk = sp.risk(Xs[:, sc.support()])
    out["published_signature_performance"] = {
        "superpc_threshold": round(float(sp.thr_), 4),
        "superpc_components": int(sp.ncomp_),
        "per_cohort_cindex": {c: round(float(cindex(
            time_[np.flatnonzero((s.cohort == c).values)],
            event[np.flatnonzero((s.cohort == c).values)],
            risk[np.flatnonzero((s.cohort == c).values)])), 4) for c in cohorts},
        "external_pooled_cindex": round(float(cindex(
            time_[np.flatnonzero((s.cohort != "TCGA").values)],
            event[np.flatnonzero((s.cohort != "TCGA").values)],
            risk[np.flatnonzero((s.cohort != "TCGA").values)])), 4),
    }
    # a plain Cox model on the eight genes, as a reference for the pair above
    from coxfast import cox_newton
    bb, _, _ = cox_newton(Xs[tr], time_[tr], event[tr])
    r2 = Xs @ bb
    out["published_signature_performance"]["plain_cox_on_eight_genes"] = {
        "per_cohort_cindex": {c: round(float(cindex(
            time_[np.flatnonzero((s.cohort == c).values)],
            event[np.flatnonzero((s.cohort == c).values)],
            r2[np.flatnonzero((s.cohort == c).values)])), 4) for c in cohorts},
        "coefficients": {g: round(float(v), 6) for g, v in zip(have, bb)},
        "pearson_vs_published": round(float(np.corrcoef(
            [float(v) for v in bb], [pub_coef[g] for g in have])[0, 1]), 4),
        "sign_agreement_vs_published": round(float(np.mean(
            [np.sign(float(v)) == np.sign(pub_coef[g]) for v, g in zip(bb, have)])), 4),
    }

    (HERE / "a0_check.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
