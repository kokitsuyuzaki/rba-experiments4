"""S002 (doi:10.1016/j.nicl.2021.102765): build the ROI matrices that go *into* ComBat.

The three CSV files committed to the authors' own repository (brent-munsell/enigma_roi, commit e97e10b,
2020-11-18) are the ENIGMA-Epilepsy ROI tables the released pipeline reads: `all.csv` is the structural
(FreeSurfer, Desikan-Killiany) table, `FA.csv` and `RD.csv` the diffusion (JHU atlas) tables. They are *not*
harmonised: the per-feature one-way ANOVA F for Site is large in all three (see notes.md), so these are the
matrices the harmonisation step consumes.

Row filtering here is exactly `enigma_data.parse()` of the released code: drop the non-feature columns listed
per modality, then drop every row that has a null or non-positive value in any feature column. That filter
reproduces the paper's own cohort counts (187 TLE-HS-L, 149 TLE-HS-R structural; 1069 FA controls; 976 RD
controls) - see studies/S002/cohorts.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/S002")
OUT = Path("/data/rba4/processed/S002"); OUT.mkdir(parents=True, exist_ok=True)

# enigma_data.py: self.remove_columns, per data_opt
DROP = {
    "all": ["SubjID", "Dx", "Handedness", "DURILL", "AO"],
    "FA": ["SubjID", "Dx", "JME", "Handedness", "DURILL", "AO", "RESPONSE", "ENGEL", "TLEMTS", "TLEnonlesion", "patientsexunspecified"],
    "RD": ["SubjID", "Dx", "JME", "Handedness", "DURILL", "AO", "RESPONSE", "ENGEL", "TLEMTS", "TLEnonlesion", "patientsexunspecified"],
}
# SDx coding, fixed by matching the released tables to the cohort counts printed in the paper (see notes.md)
SDX = {
    "all": {0: "HC", 1: "other_epilepsy", 2: "GGE", 3: "TLE_HS_L", 4: "TLE_HS_R"},
    "FA": {0: "HC", 2: "GGE", 3: "TLE_HS_L", 4: "TLE_HS_R", 5: "TLE_NS_L", 6: "TLE_NS_R", 7: "other_7", 8: "other_8"},
}
SDX["RD"] = SDX["FA"]


def parse(opt):
    """enigma_data.parse(): drop columns, drop rows with a null or non-positive feature, recode the sites.

    The site recoding is the released loop at enigma_data.py lines 141-146 - sites numbered 1..n in order of
    first appearance - and is needed because FA.csv and RD.csv carry site *names* ("Bonn") where all.csv
    carries integers.
    """
    d = pd.read_csv(RAW / f"{opt}.csv").drop(columns=DROP[opt])
    assert list(d.columns[:4]) == ["Site", "SDx", "Age", "Sex"], list(d.columns[:4])
    for i in range(4, len(d.columns)):                      # the released loop starts at the first feature
        d = d.drop(d[d.iloc[:, i].isnull()].index, axis=0)
        d = d.drop(d[d.iloc[:, i] <= 0].index, axis=0)
    names = list(dict.fromkeys(d["Site"]))
    d["Site"] = d["Site"].map({s: i + 1 for i, s in enumerate(names)}).astype(int)
    return d.reset_index(drop=True), [str(s) for s in names]


def main():
    report = {}
    for opt in ("all", "FA", "RD"):
        d, names = parse(opt)
        feats = list(d.columns[4:])
        d.to_pickle(OUT / f"{opt}.pkl")
        report[opt] = dict(n_rows=int(len(d)), n_features=len(feats), n_sites=int(d.Site.nunique()),
                           sdx_counts={SDX[opt].get(int(k), str(k)): int(v) for k, v in d.SDx.value_counts().sort_index().items()},
                           first_feature=feats[0], last_feature=feats[-1], site_codes=dict(enumerate(names, start=1)))
    Path(__file__).with_name("cohorts.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
