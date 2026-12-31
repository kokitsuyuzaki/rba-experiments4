"""N0073 (10.1016/j.jgeb.2026.100715) -- rebuild the two compartment matrices of GSE107746.

The paper re-quantified the raw FASTQ files with Salmon, summarised them with tximport,
filtered with edgeR and normalised with TMM.  GEO deposits no count matrix for GSE107746, only
the original authors' log2 FPKM table (26,365 genes x 151 libraries), so the TMM step itself is
not reproducible here and the audit works from the deposited log2 FPKM values, which are a
within-library transform and carry nothing across samples.  Fidelity F3; the L2 normalisation
path is recorded as untestable rather than measured.

The series matrix lists exactly the paper's 148 libraries, with the developmental stage in a
`developmental stage:` characteristic.  Compartment comes from the library title: titles ending
in O are oocytes (77, the paper's number) and in G granulosa cells (71, likewise).

Writes /data/rba4/processed/N0073/{oocyte_X.npy,oocyte_meta.tsv,granulosa_X.npy,
granulosa_meta.tsv,genes.txt}.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0073")
OUT = Path("/data/rba4/processed/N0073")
ORDER = {"Primordial": 0, "Primary": 1, "Secondary": 2, "Antral": 3, "Preovulatory": 4}


def series_meta():
    head = {}
    with gzip.open(RAW / "GSE107746_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k = line.split("\t")[0][1:]
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                head.setdefault(k, []).append(v)
    title = head["Sample_title"][0]
    gsm = head["Sample_geo_accession"][0]
    stage = None
    for c in head["Sample_characteristics_ch1"]:
        if c[0].startswith("developmental stage:"):
            stage = [x.split(":", 1)[1].strip() for x in c]
    assert stage is not None
    track = ["oocyte" if t.rstrip().upper().endswith("O") else "granulosa" for t in title]
    return pd.DataFrame(dict(title=title, sample=gsm, stage=stage, track=track))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = series_meta()
    fpkm = pd.read_csv(RAW / "GSE107746_Folliculogenesis_FPKM.log2.txt.gz", sep="\t",
                       index_col=0)
    # one library is `Primary_follicle_b23G` in GEO's sample title and `...B23G` in the
    # deposited table; matched case-insensitively
    bykey = {c.lower(): c for c in fpkm.columns}
    missing = [t for t in meta.title if t.lower() not in bykey]
    assert not missing, missing[:5]
    fpkm = fpkm.loc[:, [bykey[t.lower()] for t in meta.title]]
    # the deposited table is named ".log2" but holds linear FPKM; log2(x+1) per library
    linear = float(np.nanmax(fpkm.to_numpy(dtype=float))) > 30
    V = np.log2(fpkm.to_numpy(dtype=float) + 1.0) if linear else fpkm.to_numpy(dtype=float)
    genes = fpkm.index.astype(str).to_numpy()

    s = dict(n_libraries_deposited=int(len(pd.read_csv(
        RAW / "GSE107746_Folliculogenesis_FPKM.log2.txt.gz", sep="\t", nrows=1).columns)),
        n_libraries_used=int(len(meta)), deposited_values_were_linear=linear,
        per_track={k: int((meta.track == k).sum()) for k in ("oocyte", "granulosa")},
        stage_by_track={}, n_genes_deposited=int(len(genes)))

    for track in ("oocyte", "granulosa"):
        m = (meta.track == track).to_numpy()
        sub = meta[m].reset_index(drop=True)
        X = V[:, m].T
        # genes with no signal anywhere in the compartment carry no information at all
        nz = (X > 0).any(0)
        np.save(OUT / f"{track}_X.npy", X[:, nz])
        sub = sub.assign(order=[ORDER[x] for x in sub.stage])
        sub.to_csv(OUT / f"{track}_meta.tsv", sep="\t", index=False)
        (OUT / f"{track}_genes.txt").write_text("\n".join(genes[nz]) + "\n")
        s["stage_by_track"][track] = sub.stage.value_counts().to_dict()
        s[f"{track}_shape"] = [int(X.shape[0]), int(nz.sum())]

    (OUT / "genes.txt").write_text("\n".join(genes) + "\n")
    print(json.dumps(s, indent=2))
    (OUT / "prepare_summary.json").write_text(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
