"""S002: how much of the outcome the scanning site alone predicts.

The direction of the ComBat effect in this paper only makes sense if site is confounded with diagnosis: the
cohorts are centre-matched but the patient-to-control ratio differs enormously between centres, so "which site
is this" is partly an answer to "is this a patient". Harmonisation removes that nuisance; removing it more
thoroughly (ComBat fitted on everyone) lowers accuracy more. This script measures the confounding directly,
with no ROI data involved: the accuracy of predicting the label from the site code alone, scored out of fold on
the same 80/20 splits and the same per-seed balanced cohorts that run.py uses.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import splits
from pipeline import cohort

# the dataset names of run.py, so the two JSON files key alike
TASKS = [("all", "all_TLE_HS_vs_HC", (3, 4), (0,), 0),
         ("all", "all_TLE_HS_vs_HC_sitefilter", (3, 4), (0,), 10),
         ("all", "all_lateralisation_L_vs_R", (4,), (3,), 10),
         ("FA", "diffusion_FA_TLE_HS_vs_HC", (3, 4), (0,), 10)]


def main():
    out = {}
    for opt, name, pos, neg, mg in TASKS:
        d = pd.read_pickle(f"/data/rba4/processed/S002/{opt}.pkl")
        accs, imb = [], None
        for seed in range(20):
            X, y, idx, site = cohort(d, pos, neg, seed=seed, min_group=mg)
            tr, te = splits(y, "holdout", seed=seed, test_size=0.2)[0]
            # majority label of each site among the training rows, applied to the held-out rows
            rule = pd.Series(y[tr]).groupby(pd.Series(site[tr])).mean()
            pred = np.array([1 if rule.get(s, 0.5) > 0.5 else 0 for s in site[te]])
            accs.append(float((pred == y[te]).mean()))
            if imb is None:
                t = pd.crosstab(pd.Series(site, name="site"), pd.Series(y, name="label"))
                imb = {int(s): [int(t.loc[s, 0]) if 0 in t.columns else 0, int(t.loc[s, 1]) if 1 in t.columns else 0]
                       for s in t.index}
        out[name] = dict(
            site_only_accuracy_mean=round(float(np.mean(accs)), 4), site_only_accuracy_sd=round(float(np.std(accs, ddof=1)), 4),
            n_sites=len(imb), sites_with_one_class_only=int(sum(1 for v in imb.values() if 0 in v)),
            label_1_fraction_per_site_min=round(min(v[1] / (v[0] + v[1]) for v in imb.values()), 3),
            label_1_fraction_per_site_max=round(max(v[1] / (v[0] + v[1]) for v in imb.values()), 3),
            counts_per_site_seed0={k: v for k, v in sorted(imb.items())})
    Path(__file__).with_name("site_confound.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {a: b for a, b in v.items() if a != "counts_per_site_seed0"} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
