"""N0089: GSE159104 transcript counts -> the gene x participant matrix that goes INTO the cohort-wide filter.

Only the steps the paper calls participant-agnostic and that use nothing from other samples are done here:
summing the isoforms of a gene within a library, and averaging the technical replicates of one participant.
The low-expression filter (the step under test), the log2 transform, the Y-gene panel, the variance ranking,
the z-scoring and the graph are all in run.py.

Also builds the STRING v11.5 edge list restricted to gene symbols present in the matrix (a fixed external
reference: it is the same in every condition).
"""
import gzip
import sys
from pathlib import Path
import numpy as np, pandas as pd

RAW, OUT = Path("/data/rba4/raw/N0089"), Path("/data/rba4/processed/N0089")
OUT.mkdir(parents=True, exist_ok=True)
STRING_CUTOFF = 400          # "confidence >= 0.4" (STRING stores the combined score as 0-1000)


def build_expression():
    s = pd.read_csv(RAW / "GSE159104_samples.txt.gz", sep="\t")
    s.columns = [c.strip() for c in s.columns]
    s["participant"] = s["Sample Name"].str.replace(r"_rep\d+$", "", regex=True)
    assert len(s) == 154 and s["participant"].nunique() == 76, (len(s), s["participant"].nunique())

    cnt = pd.read_csv(RAW / "GSE159104_DGE_raw_154samples.txt.gz", sep="\t", low_memory=False)
    meta_cols = list(cnt.columns[:8])
    chans = list(cnt.columns[8:])
    assert len(chans) == 154, len(chans)
    assert set(chans) == set(s["Channel"]), "channel names do not match the sample table"

    # sum the isoforms sharing a gene symbol, within each library
    g = cnt.groupby(cnt["Gene name"].astype(str))[chans].sum()
    g = g[g.index != "nan"]
    # average the technical replicates of one participant
    ch2p = dict(zip(s["Channel"], s["participant"]))
    expr = g.rename(columns=ch2p).T.groupby(level=0).mean().T
    parts = s.drop_duplicates("participant").set_index("participant").loc[expr.columns]
    lab = parts["ADHD_Status"].to_numpy()
    out = pd.DataFrame(dict(participant=expr.columns, label=lab, pair=parts["Pair grouping"].to_numpy(),
                            twin_status=parts["Twin Status"].to_numpy(),
                            n_replicates=s.groupby("participant").size().loc[expr.columns].to_numpy()))
    # one group per twin pair, one singleton group per unrelated participant
    twin = out["twin_status"].astype(str).str.contains("discordant")
    out["group"] = np.where(twin, "pair_" + out["pair"].astype(str), "solo_" + out["participant"].astype(str))
    expr.to_pickle(OUT / "gene_counts.pkl")
    out.to_csv(OUT / "participants.tsv", sep="\t", index=False)
    print("genes x participants", expr.shape, "labels", out.label.value_counts().to_dict())
    print("twin groups", int(twin.sum() // 2), "groups", out.group.nunique())


def build_string(symbols):
    info = pd.read_csv(RAW / "string/9606.protein.info.v11.5.txt.gz", sep="\t")
    p2s = dict(zip(info.iloc[:, 0], info["preferred_name"]))
    keep = set(symbols)
    rows = []
    with gzip.open(RAW / "string/9606.protein.links.v11.5.txt.gz", "rt") as f:
        next(f)
        for line in f:
            a, b, sc = line.split()
            sc = int(sc)
            if sc < STRING_CUTOFF:
                continue
            x, y = p2s.get(a), p2s.get(b)
            if x is not None and y is not None and x in keep and y in keep and x < y:
                rows.append((x, y, sc / 1000.0))
    e = pd.DataFrame(rows, columns=["a", "b", "confidence"]).drop_duplicates(["a", "b"])
    e.to_csv(OUT / "string_edges.tsv.gz", sep="\t", index=False)
    print("STRING edges at confidence >= 0.4 between symbols present in the matrix:", len(e))


if __name__ == "__main__":
    if not (OUT / "gene_counts.pkl").exists() or "--force" in sys.argv:
        build_expression()
    expr = pd.read_pickle(OUT / "gene_counts.pkl")
    if not (OUT / "string_edges.tsv.gz").exists() or "--force" in sys.argv:
        build_string(expr.index)
    p = pd.read_csv(OUT / "participants.tsv", sep="\t")
    print(expr.shape, p.shape, p.label.value_counts().to_dict(), "groups", p.group.nunique())
