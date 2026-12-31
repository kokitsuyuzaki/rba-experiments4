"""N0350 (doi:10.1371/journal.pntd.0002298): the HG-Focus matrix and the three dengue illness phases.

The paper's first reported performance is the three-phase classification: "For the classification of dengue
disease phases, 2-level cross-validation using all of the data on the HG focus chips returned a Normalized
Accuracy Estimate = 88%.  The 1-level cross-validation returned a top model which used 65 variables and
yielded a Normalized Correction Rate of 91%".  The matrix that goes into the ANOVA filter and the
classifiers is the RMA-normalised HG-Focus series matrix, GSE43777-GPL201.

Writes /data/rba4/processed/N0350/matrix.npz with

    X        (168, 8793) float32, log2 RMA values as deposited
    y        (168,)      0 early acute, 1 late acute, 2 convalescent
    phase    (168,)      the deposited phase string
    patient  (168,)      subject number, for the grouped sensitivity condition
    stage    (168,)      G0..G7
    severity (168,)      DF or DHF
    ids, genes

Note on what cannot be audited here: RMA itself is one of the paper's cross-sample steps ("The CEL files
were normalized at the probe level using the Robust Multi-chip Average (RMA) method built into the Partek
Genomic Suite software ... background correction, normalization of the quantiles, and median polish
summarization"), and the deposited series matrix is its *output*, so the input to that step is not in this
file.  prepare.py records it; run.py does not test it.
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0350/GSE43777-GPL201_series_matrix.txt.gz")
D = Path("/data/rba4/processed/N0350")
PHASES = {"Early Acute": 0, "Late Acute": 1, "Convalenscent": 2}


def read_series(path):
    meta, head, rows = {}, None, []
    with gzip.open(path, "rt", errors="ignore") as f:
        table = False
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if table:
                parts = [p.strip('"') for p in line.split("\t")]
                if head is None:
                    head = parts
                else:
                    rows.append(parts)
            elif line.startswith("!Sample_"):
                k = line.split("\t")[0][1:]
                meta.setdefault(k, []).append([p.strip('"') for p in line.split("\t")[1:]])
    gsm = head[1:]
    genes = np.array([r[0] for r in rows])
    X = np.array([[float(v) if v not in ("", "null", "NA") else np.nan for v in r[1:]] for r in rows]).T
    return meta, np.array(gsm), genes, X


def characteristic(meta, prefix):
    """One characteristic per sample, searched across blocks.

    GSE43777 does not deposit its characteristics in a fixed order: the same field sits in block 3 for one
    sample and block 4 for the next, so a block cannot be read as a column.  Each sample's blocks are
    therefore searched for the field by name.
    """
    blocks = meta["Sample_characteristics_ch1"]
    n = len(blocks[0])
    out = []
    for i in range(n):
        hit = [b[i].split(":", 1)[1].strip() for b in blocks
               if b[i].lower().startswith(prefix.lower() + ":")]
        assert len(hit) == 1, (prefix, i, hit)
        out.append(hit[0])
    return np.array(out)


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    meta, gsm, genes, X = read_series(RAW)
    phase = characteristic(meta, "phase")
    patient = characteristic(meta, "patient no.")
    stage = characteristic(meta, "Stage")
    severity = characteristic(meta, "severity")
    assert set(phase) == set(PHASES), sorted(set(phase))
    y = np.array([PHASES[p] for p in phase])
    assert not np.isnan(X).any(), "the deposited HG-Focus matrix has no missing values"

    np.savez_compressed(D / "matrix.npz", X=X.astype(np.float32), y=y, phase=phase, patient=patient,
                        stage=stage, severity=severity, ids=gsm, genes=genes)
    chk = dict(
        n_samples=int(len(y)), n_genes=int(X.shape[1]), published_n_probesets=8793,
        n_by_phase=dict(zip(*(a.tolist() for a in np.unique(phase, return_counts=True)))),
        n_by_stage=dict(zip(*(a.tolist() for a in np.unique(stage, return_counts=True)))),
        n_by_severity=dict(zip(*(a.tolist() for a in np.unique(severity, return_counts=True)))),
        n_patients=int(len(np.unique(patient))),
        samples_per_patient=dict(zip(*(a.tolist() for a in np.unique(
            np.unique(patient, return_counts=True)[1], return_counts=True)))),
        published_cohort="51 DF and 13 DHF subjects, 64 in all (abstract and Table 2)",
        value_range=[float(X.min()), float(X.max())],
        deposited_values="log2 RMA, normalised by the submitters: the input to the paper's own RMA step is "
                         "not in the series matrix",
    )
    (D / "prepare_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
