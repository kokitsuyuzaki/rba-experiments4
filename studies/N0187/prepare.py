"""N0187 (doi:10.3390/cimb48101039): GSE121212 raw counts -> the 48 AD skin samples x the AD-associated gene set.

The paper's bulk analysis uses "a public bulk RNA-seq dataset of skin biopsies from patients with AD (GEO
accession GSE121212), comprising lesional (n = 20) and non-lesional (n = 27) samples; 20 patients contributed
both a lesional and a non-lesional sample".

GEO holds 147 samples. The AD block is 21 lesional, 27 non-lesional and 6 chronic_lesion; the six
chronic lesions belong to patients AD_032-AD_037, who contribute no lesional sample, and 21 patients contribute
both a lesional and a non-lesional sample. The paper's 20 + 27 is therefore one lesional sample short of the
public record and the text does not say which sample was dropped. This script keeps all 21 lesional and all 27
non-lesional samples (48 in total) and records the discrepancy; `run.py` also reports, for each of the 21
"drop one lesional" variants, how closely the differential-expression screen reproduces the 29 candidate
features the authors list in Supplementary Table S2, so that the choice is visible rather than assumed.

The 134-gene AD-associated set, the 29 candidate features of Figure 7A and the 14 LASSO-selected features of
Figures 7D-8 all come from Supplementary Table S2 of the paper itself (cimb-48-01039-s001.zip, fetched from
the publisher's public supplementary endpoint without a login). They are what makes every intermediate count
of the cascade checkable.

Counts are turned into log2(CPM + 1). That is a per-sample transform: a sample's values depend only on its own
library, so it is not a fitted step and carries no `leak` label (subagent_brief step 2).
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0187")
OUT = Path("/data/rba4/processed/N0187")
OUT.mkdir(parents=True, exist_ok=True)
SUPP = RAW / "supp_unzipped/Supplementary Table S2.xlsx"


def series_meta(path):
    meta = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                p = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
                meta.setdefault(p[0], []).append(p[1:])
    return meta


m = series_meta(RAW / "GSE121212_series_matrix.txt.gz")
samples = pd.DataFrame(dict(
    title=m["!Sample_title"][0],
    gsm=m["!Sample_geo_accession"][0],
    condition=[x.split(": ", 1)[1] for x in m["!Sample_characteristics_ch1"][0]],
    skin=[x.split(": ", 1)[1] for x in m["!Sample_characteristics_ch1"][1]]))
assert len(samples) == 147, len(samples)
assert samples.condition.value_counts().to_dict() == {"PSO": 55, "AD": 54, "CTRL": 38}
assert samples.skin.value_counts().to_dict() == {"non-lesional": 54, "lesional": 49, "healthy": 38,
                                                 "chronic_lesion": 6}

ad = samples[(samples.condition == "AD") & (samples.skin.isin(["lesional", "non-lesional"]))].copy()
ad["patient"] = ad.title.str.extract(r"(AD_\d+)")[0]
ad = ad.sort_values(["patient", "skin"]).reset_index(drop=True)
assert len(ad) == 48 and ad.skin.value_counts().to_dict() == {"non-lesional": 27, "lesional": 21}

counts = pd.read_csv(RAW / "GSE121212_readcount.txt.gz", sep="\t", index_col=0)
assert counts.shape == (31364, 147), counts.shape
assert set(ad.title) <= set(counts.columns)

S = counts[ad.title.tolist()]
cpm = S / S.sum(0) * 1e6
L = np.log2(cpm + 1.0).T                       # samples x genes, per-sample normalisation only
L.index = ad.title.values

# --- the paper's own gene lists -------------------------------------------------------------------
s2 = pd.read_excel(SUPP, header=3).iloc[:134]
sym = s2["Gene symbol"].astype(str).str.strip()
ad_set = sym.tolist()
candidates = sym[s2["Candidate feature, Figure 7A (n = 29)"].notna()].tolist()
lasso14 = sym[s2["LASSO-selected feature, Figures 7D\u20138 (n = 14)"].notna()].tolist()
assert len(ad_set) == 134 and len(candidates) == 29 and len(lasso14) == 14, \
    (len(ad_set), len(candidates), len(lasso14))

present = [g for g in ad_set if g in L.columns]

X = L[present]
X.to_pickle(OUT / "expr.pkl")
ad.assign(y=(ad.skin == "lesional").astype(int)).to_csv(OUT / "samples.tsv", sep="\t", index=False)
pd.DataFrame(dict(gene=ad_set,
                  in_matrix=[g in set(L.columns) for g in ad_set],
                  candidate_fig7a=[g in set(candidates) for g in ad_set],
                  lasso_selected=[g in set(lasso14) for g in ad_set])
             ).to_csv(OUT / "ad_gene_set.tsv", sep="\t", index=False)

info = dict(
    n_samples=int(len(ad)), n_lesional=int((ad.skin == "lesional").sum()),
    n_non_lesional=int((ad.skin == "non-lesional").sum()),
    n_patients=int(ad.patient.nunique()),
    n_patients_with_both=int((ad.groupby("patient").size() == 2).sum()),
    published=dict(n_lesional=20, n_non_lesional=27, n_patients_with_both=20,
                   n_ad_gene_set=134, n_candidates=29, n_lasso=14,
                   test_auc_logistic=0.98, test_accuracy=0.93, n_train=33, n_test=14),
    n_genes_total=int(counts.shape[0]),
    n_ad_gene_set_in_matrix=int(len(present)),
    n_candidates_in_matrix=int(sum(g in set(L.columns) for g in candidates)),
    n_lasso14_in_matrix=int(sum(g in set(L.columns) for g in lasso14)),
    library_size=dict(min=int(S.sum(0).min()), median=float(S.sum(0).median()), max=int(S.sum(0).max())),
    chronic_lesion_patients=sorted(samples[(samples.condition == "AD") &
                                           (samples.skin == "chronic_lesion")].title
                                   .str.extract(r"(AD_\d+)")[0].unique().tolist()),
    assumptions=[
        "all 21 AD lesional samples are kept; the paper reports 20 and does not say which one it dropped",
        "counts are expressed as log2(CPM + 1); the paper does not state its normalisation",
        "the AD-associated gene set, the 29 candidate features and the 14 LASSO features are taken from the "
        "paper's own Supplementary Table S2",
    ],
)
(OUT / "prepare_check.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
