"""S002: check rba4.steps.ComBat against the exact estimator the released pipeline calls.

`NeuroCombatModel` of brent-munsell/enigma_roi wraps `neurocombat_sklearn.CombatModel`. This script fits both
that class and `rba4.steps.ComBat` on the structural cohort of this paper, with the same batch (site) and the
same covariates (sex discrete, age continuous), and reports how far apart they are. It also reports the site
effect before and after harmonisation, which is how we know the released CSV tables are the *unharmonised*
input matrices rather than an already-corrected product.

`neurocombat_sklearn` 0.1.1 was written against scikit-learn < 1.2 and constructs `OneHotEncoder(sparse=False)`;
the shim below renames that argument and changes nothing else.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import sklearn.preprocessing as pp
import neurocombat_sklearn.neurocombat_sklearn as ncs
ncs.OneHotEncoder = lambda sparse=False, **kw: pp.OneHotEncoder(sparse_output=sparse, **kw)
from neurocombat_sklearn import CombatModel
from rba4.steps import ComBat


def site_f(M, site):
    """Median over features of the one-way ANOVA F for site."""
    return float(np.median([stats.f_oneway(*[M[site == s, j] for s in np.unique(site) if (site == s).sum() > 1]).statistic
                            for j in range(M.shape[1])]))


def main():
    d = pd.read_pickle("/data/rba4/processed/S002/all.pkl")
    sub = d[(d.SDx == 0) | (d.SDx.isin([3, 4]))]
    F = sub.iloc[:, 4:].to_numpy(float)
    site, sex, age = sub.Site.to_numpy(float), sub.Sex.to_numpy(float), sub.Age.to_numpy(float)
    A = ComBat(n_cov=2).fit(np.column_stack([site, sex, age, F])).transform(np.column_stack([site, sex, age, F]))
    B = CombatModel().fit_transform(F, site[:, None], sex[:, None], age[:, None])
    out = dict(cohort="all.csv, SDx in {0,3,4}", n=int(len(F)), n_features=int(F.shape[1]), n_sites=int(len(np.unique(site))),
               max_abs_difference=float(np.abs(A - B).max()), value_sd=float(B.std()),
               max_difference_in_sd_units=float(np.abs(A - B).max() / B.std()),
               pearson_r=float(np.corrcoef(A.ravel(), B.ravel())[0, 1]),
               median_site_F_raw=site_f(F, site), median_site_F_rba4=site_f(A, site), median_site_F_authors=site_f(B, site))
    Path(__file__).with_name("fidelity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
