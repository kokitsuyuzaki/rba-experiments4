#!/usr/bin/env python3
"""Write the supplementary tables S1-S10 as TSV files, and an index describing each.

Nothing here is retyped: every table is a view of a file the pipeline already produced, so a supplementary
table cannot drift from the main text. Tables with no rows yet are written with their header and recorded in
the index as empty, rather than silently skipped.
"""
import json
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2]
T = R / "results/tables"
LIT = R / "literature"
OUT = R / "manuscript/supplementary"


def read(path, **kw):
    return pd.read_csv(path, sep="\t", engine="python", on_bad_lines="skip", **kw) if Path(path).exists() else pd.DataFrame()


def triage() -> pd.DataFrame:
    parts = [read(f) for f in sorted(LIT.glob("triage_*.tsv"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tri, st = triage(), read(T / "studies.tsv")
    perf, abl = read(T / "performance.tsv"), read(T / "ablation.tsv")
    prim = read(T / "primary.tsv")
    prim = prim[prim.is_primary == 1] if "is_primary" in prim else prim

    # S5 and S6 are the two halves of the comparison: what the paper said, and what the two runs gave
    s5_cols = [c for c in ["study_id", "doi", "year", "journal", "metric", "published", "fidelity"] if c in st]
    s5 = st[s5_cols].merge(prim[["study_id", "A", "B"]] if len(prim) else pd.DataFrame(columns=["study_id", "A", "B"]),
                           on="study_id", how="left").rename(columns={"A": "reproduced_leaky", "B": "corrected"})
    s6_cols = [c for c in ["study_id", "dataset", "model", "metric", "family", "A", "B", "delta", "n_seeds",
                           "is_primary"] if c in perf]

    tables = {
        "S1_search": read(LIT / "search_log.tsv"),
        "S2_evidence": tri[[c for c in ["study_id", "doi", "decision", "leak_classes", "evidence_level",
                                        "quote", "quote_section", "reason_code"] if c in tri]] if len(tri) else tri,
        "S3_availability": tri[[c for c in ["study_id", "doi", "accession", "data_url", "code_url",
                                            "download_ok", "notes"] if c in tri]] if len(tri) else tri,
        "S4_metadata": st,
        "S5_published_vs_reproduced": s5,
        "S6_leaky_vs_corrected": perf[s6_cols] if len(perf) else perf,
        "S7_ablation": abl,
        "S8_rankings": perf[s6_cols].assign(
            rank_A=perf.groupby(["study_id", "dataset", "metric"]).A.rank(ascending=False),
            rank_B=perf.groupby(["study_id", "dataset", "metric"]).B.rank(ascending=False),
        ) if len(perf) else perf,
        "S9_reasons": (tri[tri.decision != "eligible"][[c for c in ["study_id", "doi", "decision", "reason_code",
                                                                    "notes"] if c in tri]] if len(tri) else tri),
        "S10_software": read(T / "software.tsv"),
    }
    index = []
    for name, df in tables.items():
        f = OUT / f"{name}.tsv"
        df.to_csv(f, sep="\t", index=False)
        index.append(dict(table=name.split("_")[0], file=f.name, rows=len(df),
                          columns=", ".join(map(str, df.columns))))
    pd.DataFrame(index).to_csv(OUT / "index.tsv", sep="\t", index=False)
    for r in index:
        print(f"{r['table']:>3}  {r['rows']:>6} rows  {r['file']}")


main()
