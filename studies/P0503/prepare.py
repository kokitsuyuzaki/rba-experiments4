"""P0503: build the county-level matrix that goes *into* the paper's recursive feature elimination.

Inputs (both public, no login, no application):
  /data/rba4/raw/P0503/EQI/PCA_Input_Variables.csv   EPA Environmental Quality Index 2006-2010 input
                                                     variables, 3143 counties x 140 variables, in the
                                                     transformed form the EPA distributes ("_ln" columns).
  /data/rba4/raw/P0503/AD/alz13081-sup-0004-table2.csv  Supporting Information Table S2 of Dhana/Rajan et al.
                                                     2023 (doi:10.1002/alz.13081), 3142 counties.

Output: /data/rba4/processed/P0503/county.pkl  -- DataFrame with AD_PREV_MEAN, Counties, stfips, State and the
138 candidate predictors, in the column order of the EPA file.

Predictor set: the 140 non-identifier EPA columns minus `cat_RUCC` (the rural-urban continuum *category*, not an
indicator; the paper says "All predictors were numeric EQI variables") and minus `DEMO2008` (the 2008 presidential
vote share, i.e. "One variable related to political leaning was excluded to maintain analytic neutrality"),
leaving exactly the 138 candidate predictors the paper reports.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/P0503")
OUT = Path("/data/rba4/processed/P0503"); OUT.mkdir(parents=True, exist_ok=True)

STATE = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
         "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
         "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
         "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
         "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
         "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
         "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
         "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
         "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
         "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}

# EPA county names that the 2020 bridged-race file (and therefore the AD table) spells differently or has
# renamed/split.  Key: normalised EPA name+state. Value: list of normalised AD names+state to average
# (population weighted) -- only Valdez-Cordova has more than one, having been split into Chugach and
# Copper River Census Areas in 2019.
ALIAS = {
    "dona ana county|new mexico": ["dona ana county|new mexico"],          # "Doña Ana" -> accent stripped
    "hoonah angoon census area, ak|alaska": ["hoonah angoon census area|alaska"],
    "la salle county|illinois": ["lasalle county|illinois"],
    "la salle parish|louisiana": ["lasalle parish|louisiana"],
    "petersburg census area|alaska": ["petersburg borough|alaska"],
    "price of wales hyder census area|alaska": ["prince of wales hyder census area|alaska"],
    "shannon county|south dakota": ["oglala lakota county|south dakota"],  # renamed 2015 (46113 -> 46102)
    "wade hampton census area|alaska": ["kusilvak census area|alaska"],    # renamed 2015 (02270 -> 02158)
    "valdez cordova census area|alaska": ["chugach census area|alaska", "copper river census area|alaska"],
}

def norm(s):
    s = str(s).strip().lower().replace(".", "").replace("'", "").replace("-", " ").replace(",", " ")
    s = (s.replace("\u00f1", "n").replace("\u00e1", "a").replace("\u00e9", "e").replace("\u00ed", "i")
          .replace("\u00f3", "o").replace("\u00fa", "u"))
    return " ".join(s.split())

def main():
    e = pd.read_csv(RAW / "EQI/PCA_Input_Variables.csv", encoding="ISO-8859-1", low_memory=False)
    a = pd.read_csv(RAW / "AD/alz13081-sup-0004-table2.csv")
    assert e.shape == (3143, 143), e.shape
    assert a.shape == (3142, 9), a.shape

    # --- outcome: the point estimate of "Prevalence, % (95%CI)" -----------------------------------------
    a["prev"] = a["Prevalence, % (95%CI)"].astype(str).str.extract(r"^\s*([\d.]+)")[0].astype(float)
    a["n65"] = a["No. of people age 65y and older, in thousands"].astype(float)
    a["cn"] = a.Counties.str.rsplit(",", n=1).str[0]
    a["sn"] = a.Counties.str.rsplit(",", n=1).str[1]
    a["key"] = a.cn.map(norm) + "|" + a.sn.map(norm)
    assert a.key.is_unique
    ad = a.set_index("key")

    e["key"] = [norm(c) + "|" + norm(STATE[s]) for c, s in zip(e.County_Name, e.State)]
    # EPA writes a handful of Alaska names with a trailing ", AK"
    e["key"] = [k.replace(" ak|alaska", "|alaska") if k.endswith(" ak|alaska") else k for k in e.key]

    prev, names, miss = [], [], []
    for k in e.key:
        ks = ALIAS.get(k, [k])
        ks = [x for x in ks if x in ad.index]
        if not ks:
            prev.append(np.nan); names.append(""); miss.append(k); continue
        w = ad.loc[ks, "n65"].to_numpy(float)
        prev.append(float(np.average(ad.loc[ks, "prev"].to_numpy(float), weights=w if w.sum() > 0 else None)))
        names.append(" + ".join(ad.loc[ks, "Counties"]))
    e["AD_PREV_MEAN"] = prev; e["Counties"] = names

    drop = ["stfips", "State", "County_Name", "cat_RUCC", "DEMO2008"]
    V = [c for c in e.columns if c not in drop + ["key", "AD_PREV_MEAN", "Counties"]]
    assert len(V) == 138, len(V)

    d = e.dropna(subset=["AD_PREV_MEAN"]).reset_index(drop=True)
    X = d[V].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = pd.concat([d[["AD_PREV_MEAN", "Counties", "stfips", "State"]], X], axis=1)
    out.to_pickle(OUT / "county.pkl")

    print(f"counties with no AD estimate (dropped): {len(miss)} -> {miss}")
    print(f"n = {len(out)}  predictors = {len(V)}")
    print(f"outcome mean {out.AD_PREV_MEAN.mean():.4f}  min {out.AD_PREV_MEAN.min():.2f}  max {out.AD_PREV_MEAN.max():.2f}")
    print(f"missing predictor cells after coercion: {int(X.isna().sum().sum())}  "
          f"(non-finite cells in the EPA file: {int(np.isinf(d[V].to_numpy(float)).sum())})")
    print("wrote", OUT / "county.pkl")

if __name__ == "__main__":
    main()
