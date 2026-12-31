"""Selection stability: how much the chosen feature set changes when the selection moves inside the fold.

The analysis plan asks for this alongside the performance comparison, because a paper whose number survives the
correction may still name a different set of biomarkers. The studies record the overlap in their own notes
rather than in a common key, so each row here carries the sentence it was taken from: a reader can check every
value against the study's own record without trusting this file.

Only one quantity is collected: the Jaccard index between the feature set chosen on all samples (condition A)
and the set chosen inside a fold (condition B). Overlaps of a different kind -- agreement with an author's
released list, stability of an unsupervised filter -- are recorded in the study notes but are not this quantity
and are not pooled with it.
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parents[2]

ROWS = [
    # study, value, what the fold-specific set is compared with, the sentence in studies/<ID>/notes.md
    ("N0004", 0.69, "MSPJ's ten genes, per-fold against all 107 samples",
     "under condition B the per-fold sets overlap that reference at a Jaccard of 0.69 for MSPJ, 0.65 for limma, "
     "0.57 for the t-test, 0.73 for Wilcoxon and 0.70 for SNR"),
    ("N0011", 0.123, "1075 proteins, per-fold against all 53 samples",
     "moving the selection inside the fold (B, Jaccard 0.123) changes almost nothing about that"),
    ("N0028", 0.39, "LASSO genes, per-fold against all samples",
     "under condition B the per-fold selections overlap that reference set at a Jaccard of only 0.39"),
    ("P0503", 0.796, "15 county-level drivers, random folds against all 3141 counties",
     "mean Jaccard between selections: 0.903 fitted on all rows, 0.796 inside random folds"),
    ("P0503_state", 0.582, "15 county-level drivers, state-held-out folds against all 3141 counties",
     "0.582 in state-held-out folds"),
    ("N0150", 0.968, "16 symptom features, per-fold against all 5434 rows",
     "the 16 features chosen on\nall 5,434 rows are reproduced at a **Jaccard of 0.968** by selections fitted "
     "inside the training 70 %"),
    ("N0187", 0.12, "16 genes, LASSO inside the training 70% against all 48 samples",
     "while a LASSO fitted inside the training 70 % overlaps that reference set at a\n**Jaccard of 0.12**"),
    ("N0205", 0.470, "3345 screened genes, training two-thirds against all 519 patients",
     "The 3,345 genes the screen keeps on all 519 patients are reproduced\nat a **Jaccard of 0.470** by screens "
     "fitted inside the training two-thirds"),
    ("N0234_de", 0.938, "33 differentially expressed genes against a fixed panel of 72 normals, per-fold "
                        "against all 529 cases",
     "Its per-fold gene sets overlap the all-case set at a\n  **Jaccard of 0.938**"),
    ("N0234_cox", 0.655, "16 outcome-screened genes, per-fold against all 529 cases",
     "Its per-fold sets overlap the all-case 16 at a **Jaccard of 0.655**"),
    ("P1287", 0.95, "269 probes, per-fold against all 49 samples",
     "such a fold-specific list shares a Jaccard index of 0.95 with the full"),
    ("P1291", 0.89, "101 probes, per-fold against all 19 samples",
     "such a fold-specific set shares a Jaccard index of 0.89 with the 101 probes of the full data"),
]


def main() -> None:
    out = R / "results/tables/selection_stability.tsv"
    with out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["study_id", "jaccard_A_vs_B", "compared", "source_sentence"])
        for r in sorted(ROWS):
            # The quoted sentences are written across several lines in this file for legibility. A newline
            # inside a field makes the deposited table unreadable by anything that splits on lines, so each
            # field's whitespace is collapsed to single spaces on the way out.
            w.writerow([" ".join(str(f).split()) if isinstance(f, str) else f for f in r])
    vals = sorted(r[1] for r in ROWS)
    print(f"{len(ROWS)} rows -> {out}")
    print(f"range {vals[0]:.3f}-{vals[-1]:.3f}, median {vals[len(vals) // 2]:.3f}")


main()
