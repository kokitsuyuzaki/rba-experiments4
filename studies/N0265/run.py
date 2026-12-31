"""N0265: the conditions cannot be run; this records the reason code and the evidence for it.

The cohort itself is fully identified -- prepare.py reproduces all eight per-series counts of Table 1 and
names all 229 samples -- so the triage warning that "the per-series sample subsets are not specified" does
not hold once the two interchanged cfDNA accessions in Table 1 are read the right way round.

What blocks the audit is the input matrix, not the cohort:

  * GSE77269 contributes 20 of the 35 HCC solid tumours and deposits no processed values at all.  Its series
    matrix declares 0 data rows per array ("!Sample_data_row_count" = 0 for all 60 arrays) and the only
    supplementary file is GSE77269_RAW.tar, 932 MB of Illumina 450k IDATs.  Turning those into beta values
    needs a 450k/EPIC IDAT pipeline (minfi, sesame, RnBeads or methylprep); none is installed in either
    environment and none of the available R packages reads IDATs.
  * Even for the other 209 samples the deposited beta values come from eight different submitter pipelines,
    whereas the paper imported every series into RnBeads and normalised them together with BMIQ.  Rebuilding
    the matrix that goes into the feature selection therefore means re-running the authors' pipeline from
    IDATs for every series, not just for GSE77269.

Dropping the 20 arrays would leave 15 of 35 solid tumours and change the composition of one of the two
cancerous sample groups, i.e. a different cohort, which section 3 of the analysis plan excludes.  No condition
is run and nothing is tuned towards the published 0.98.
"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
D = Path("/data/rba4/processed/N0265")


def main():
    S = pd.read_csv(D / "cohort.tsv", sep="\t", index_col=0)
    A = pd.read_csv(D / "availability.tsv", sep="\t")
    assert len(S) == 229, len(S)
    out = dict(
        reason_code="RAW_MISSING",
        secondary_reason_code="ENV_FAIL",
        cohort_identified=int(len(S)),
        cohort_published=229,
        per_series=A.to_dict("records"),
        samples_with_processed_values=int(S.values_in_geo.sum()),
        samples_without=int((~S.values_in_geo).sum()),
        missing_series="GSE77269",
        missing_group="HCC solid tumour (20 of 35)",
        group_counts={k: int(v) for k, v in S.group.value_counts().items()},
        published_value=0.98,
        published_claim=("Using ANOVA in combination with random forest yielded an average accuracy score of "
                         "0.98 +/- 0.009 in a 10-fold cross validation"),
        table1_correction=("Table 1 interchanges the accessions of the two healthy-cfDNA rows: "
                           "cfDNA_NCF_pool_A/B (n=2) are GSE110185 and the eight pooled cf_Moss arrays are "
                           "GSE122126; read that way every per-series count in Table 1 is reproduced exactly"),
        note=("no A, B, C or K condition was run; see notes.md"))
    # No condition was run, so no <ID>_metrics.tsv is written: the audit's A/B contract would be a fiction
    # here.  A marker file records why, next to the other studies' results.
    f = ROOT / "results/reproduction/N0265_not_run.tsv"; f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(study_id="N0265", dataset="eight GEO methylation series", model="Random Forest",
                       condition="none", metric="accuracy", value=float("nan"), task="binary",
                       reason_code="RAW_MISSING", secondary_reason_code="ENV_FAIL",
                       detail="GSE77269 deposits no processed values (20 of 35 HCC solid tumours); "
                              "no 450k/EPIC IDAT pipeline is installed")]).to_csv(f, sep="\t", index=False)
    (ROOT / "results/reproduction/N0265_metrics.tsv").unlink(missing_ok=True)
    (ROOT / "studies/N0265/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_series"}, indent=1))
    print(A.to_string(index=False))


if __name__ == "__main__":
    main()
