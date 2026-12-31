"""What studies/N0513 rests on: the target is not in the deposit, and the projection section 9 asks for exists.

N0513 runs no condition, so the whole judgement is these checks. The first says that neither deposited clinical
table carries the Factor 4 cluster label the reported 0.951 is scored against, and that the released script
reads it from a model object the deposit does not contain. The second answers section 9 of the instructions in
the affirmative for a model of this family - the least-squares projection onto fixed weights returns the fitting
rows' own scores unchanged - which is what makes "the authors refit the model on the held-out cohort instead" a
statement about their choice rather than about an impossibility.

The study module is imported at module level, under the plain name `pipeline`, as tests/conftest.py arranges
for every per-study test file in this repository.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0513")]
from pipeline import (CUES, DEPOSIT, OMICS, RAW, TARGET_WORDS, cohort,  # noqa: E402
                      projection_recovers_training_scores, read, released_label_source, target_columns)

pytestmark = pytest.mark.skipif(not (RAW / "deidentified_share.zip").exists(),
                                reason="the Zenodo deposit is not downloaded here")


def test_no_deposited_clinical_table_carries_the_factor_4_cluster_label():
    t = target_columns()
    assert set(t) == {"clinical_ibis_patient_shared_deid.csv", "clinical_pvh_patient_shared_deid.csv"}
    for name, v in t.items():
        assert v["columns"], name
        assert v["candidate_target_columns"] == [], (name, v["candidate_target_columns"])
    # and the words that would have found it are the ones the released code uses
    assert "cluster" in TARGET_WORDS and "highrisk" in TARGET_WORDS


def test_the_released_script_reads_the_label_from_an_undeposited_model_object():
    s = released_label_source()
    assert any("cluster_fac4" in ln for ln in s["read_in_fft_script"])
    assert any("with_clusters" in ln for ln in s["read_in_fft_script"])
    assert s["written_in_figures_script"], "MEFISTO_model_figures.R must be where that object is written"
    assert s["object_present_in_deposit"] is False
    assert len(DEPOSIT) == 9 and not any("rds" in f.lower() for f in DEPOSIT)


def test_the_deposit_covers_the_papers_157_patients_but_not_its_652_samples():
    c = cohort()
    assert c["n_unique_patients"] == 157, c["n_unique_patients"]
    assert c["timepoints"] == ["D0", "D4", "D7"]
    assert c["n_unique_samples"] == 383
    assert set(c["per_omic"]) == set(OMICS)
    assert sum(v["n_samples"] for v in c["per_omic"].values()) == 1153
    assert c["n_unique_samples"] != 652 and sum(
        v["n_samples"] for v in c["per_omic"].values()) != 652, "652 is reconciled by neither count"


def test_the_least_squares_projection_returns_the_fitting_rows_own_scores():
    p = projection_recovers_training_scores()
    assert p["max_abs_difference_on_training_rows"] == pytest.approx(0.0, abs=1e-10)
    assert p["held_out_rows_projected"] == 41 and p["held_out_scores_finite"]


def test_the_four_published_cues_are_nameable_and_the_matrices_parse():
    assert len(CUES) == 4
    d = read(OMICS["cytometry_mfi"])
    assert "sample" in d.columns and d.shape == (204, 515)
    assert any("CXCR5" in c for c in d.columns), "the first cue's channel must be in the deposited MFI matrix"
