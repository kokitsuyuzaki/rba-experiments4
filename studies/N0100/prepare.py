"""N0100: the released 10-min syllable table -> the 100 x 144 x fish-day tensor that goes INTO the TCA,
plus the authors' own 45 age factors and their time-of-day / syllable factors, aligned to the same fish-days.

The tensor is the input of the step under test, so nothing here is fitted: only parsing, reshaping and the
selection of the fish-days the authors kept (a complete 144-bin day that also appears in their released
age-factor table). The dataset-wide min-max scaling of each syllable is a fitted step and lives in run.py.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/N0100"), Path("/data/rba4/processed/N0100")
OUT.mkdir(parents=True, exist_ok=True)
STATES = [f"state_{i}" for i in range(100)]
META = ["status", "minutes", "age_days", "full_fish_name", "prognosis", "prognosis_fraction", "fish_number", "lifespan"]

def build():
    tca = pd.read_csv(RAW / "df_tca_model_45_20240306.csv")
    tca_key = set(zip(tca["name"], tca["age"]))
    # pass 1: which fish-days are complete (144 bins) and were used by the authors
    m = pd.read_csv(RAW / "df_reformat_10_20240306.csv", usecols=["full_fish_name", "age_days", "minutes"])
    cnt = m.groupby(["full_fish_name", "age_days"]).size()
    keep = {k for k, v in cnt.items() if v == 144 and k in tca_key}
    print(f"fish-days: {len(cnt)} total, {(cnt == 144).sum()} complete, {len(tca_key)} in the released TCA table, {len(keep)} kept")
    del m, cnt

    # pass 2: the counts themselves, in (fish-day, time-bin, syllable) order
    rows, keys = [], []
    for ch in pd.read_csv(RAW / "df_reformat_10_20240306.csv", usecols=STATES + META,
                          dtype={s: np.float32 for s in STATES}, chunksize=400_000):
        k = list(zip(ch["full_fish_name"], ch["age_days"]))
        sel = np.array([x in keep for x in k])
        if sel.any():
            rows.append(ch.loc[sel]); keys += [x for x, s in zip(k, sel) if s]
    df = pd.concat(rows, ignore_index=True)
    df = df.sort_values(["full_fish_name", "age_days", "minutes"], kind="stable").reset_index(drop=True)
    assert len(df) == 144 * len(keep), (len(df), len(keep))

    T = df[STATES].to_numpy(np.float32).reshape(len(keep), 144, 100)
    day = df.iloc[::144][["full_fish_name", "age_days", "status", "prognosis", "prognosis_fraction",
                          "fish_number", "lifespan"]].reset_index(drop=True)
    assert (df["minutes"].to_numpy().reshape(-1, 144) == np.arange(0, 1440, 10)).all()
    day["cohort"] = [n.split("_")[-1] for n in day["full_fish_name"]]
    # the authors' age factors for exactly these fish-days, in the same order
    tca = tca.set_index(["name", "age"])
    idx = pd.MultiIndex.from_arrays([day["full_fish_name"], day["age_days"]])
    F3 = tca.loc[idx, [str(i) for i in range(45)]].to_numpy(float)
    np.save(OUT / "tensor.npy", T)
    np.save(OUT / "age_factors_published.npy", F3)
    day.to_csv(OUT / "fishdays.tsv", sep="\t", index=False)
    for name, f in [("factor_time.npy", "df_factor1_tca_45_W_20230812.csv"), ("factor_syllable.npy", "df_factor2_tca_45_W_20230812.csv")]:
        np.save(OUT / name, pd.read_csv(RAW / f, index_col=0).to_numpy(float))
    print("tensor", T.shape, "fish", day["full_fish_name"].nunique(), "ages", day["age_days"].min(), day["age_days"].max())

if __name__ == "__main__":
    if not (OUT / "tensor.npy").exists() or "--force" in sys.argv: build()
    T = np.load(OUT / "tensor.npy", mmap_mode="r"); d = pd.read_csv(OUT / "fishdays.tsv", sep="\t")
    print(T.shape, d.shape, np.load(OUT / "age_factors_published.npy").shape,
          np.load(OUT / "factor_time.npy").shape, np.load(OUT / "factor_syllable.npy").shape)
