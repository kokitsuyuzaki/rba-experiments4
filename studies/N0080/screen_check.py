"""N0080: the univariate Cox screen of pipeline.py against the authors' Supplementary Table S10.

Table S10 lists, for each of the 187 analysable vasculogenic-mimicry genes, the hazard ratio, the P value
and whether the gene passed the P < 0.05 screen. This recomputes all three from the cohort assembled by
prepare.py and reports the largest disagreement. It is separate from run.py so it can be rerun in a
minute without the condition set; run.py's A0 block covers the rest of the apparent analysis.

  PYTHONPATH=scripts python studies/N0080/screen_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from pipeline import ZScoreImpute, cox_univariate                       # noqa: E402

D = Path("/data/rba4/processed/N0080")
expr = pd.read_pickle(D / "expr.pkl")
surv = pd.read_pickle(D / "surv.pkl")
S10 = pd.read_csv(Path(__file__).parent / "published_table_s10.csv")

X = ZScoreImpute().fit_transform(expr.values.astype(float))
t = surv.values[:, 0].astype(float)
e = surv.values[:, 1].astype(int)
b, se, p, hr = cox_univariate(X, t, e)
mine = pd.DataFrame(dict(gene=list(expr.columns), hr=hr, p=p)).set_index("gene")

pub = S10.rename(columns={"HR": "hr_pub", "p": "p_pub"}).set_index("gene")
j = pub.join(mine, how="inner")
assert len(j) == len(S10) == 187, (len(j), len(S10))
d_hr = np.abs(j.hr - j.hr_pub)
d_lp = np.abs(np.log10(j.p) - np.log10(j.p_pub))
agree = int((((j.p < 0.05).astype(int)) == j.selected_nominal.astype(int)).sum())

out = dict(
    n_genes=int(len(j)),
    max_abs_hr_difference=float(d_hr.max()),
    max_abs_log10_p_difference=float(d_lp.max()),
    selection_agreement=f"{agree}/{len(j)}",
    n_selected_here=int((j.p < 0.05).sum()),
    n_selected_table_s10=int(j.selected_nominal.sum()),
    worst_gene=str(d_hr.idxmax()),
    note="Table S10 reports the hazard ratio and P value of the univariate Cox model of each "
         "vasculogenic-mimicry gene on the z-scored TCGA-CESC expression matrix",
)
(Path(__file__).parent / "screen_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
