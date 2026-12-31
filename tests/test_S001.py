"""The arithmetic studies/S001 rests on: the paper's two published confusion matrices, and the sign structure
of a two-level tensor mode.

S001 has no conditions to run - the tensor's modes are the outcome, so no out-of-sample projection exists - and
the whole judgement therefore rests on these two checks. The first says the transcription of Tables 7 and 8 is
faithful to their captions and to Table 2; the second says the discriminant feature's sign is the tissue label
by construction, which is why Table 8 makes no tissue error at all.

The study module is loaded by explicit path under a unique name: several studies in this repository ship a
module called `pipeline`, and importing them all through sys.path would hand every test the first one that
happened to be imported.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S001 = load("s001_structure_check", "studies/S001/structure_check.py")


def test_the_two_published_confusion_matrices_reproduce_their_captions():
    eight = S001.summarise("t8", S001.TABLE8, 0.375)
    seven = S001.summarise("t7", S001.TABLE7, 0.35)
    assert eight["n_samples"] == seven["n_samples"] == 144
    assert eight["error_rate_matches_caption"] and seven["error_rate_matches_caption"]
    assert eight["row_sums_match_table_2"] and seven["row_sums_match_table_2"]


def test_the_tensor_pipeline_never_confuses_the_tissue_but_the_random_forest_does():
    eight = S001.summarise("t8", S001.TABLE8, 0.375)
    seven = S001.summarise("t7", S001.TABLE7, 0.35)
    assert eight["tissue_errors"] == 0
    assert seven["tissue_errors"] > 30
    # Table 8 is unchanged by swapping tumour for normal in both indices; Table 7 is not
    assert eight["invariant_under_swapping_the_two_tissues"]
    assert eight["cells_differing_under_that_swap"] == 0
    assert not seven["invariant_under_swapping_the_two_tissues"]
    # all of the tensor pipeline's errors are in the measurement-group direction
    assert eight["measurement_group_errors"] == eight["n_samples"] - eight["correct"]


def test_the_two_level_tissue_mode_puts_the_label_in_the_features_sign():
    rows = S001.tissue_mode_sign(shape=(600, 24, 2, 3), trials=4, seed=11)
    assert all(r["tissue_entries_have_opposite_sign"] for r in rows)
    assert all(r["group_vector_single_signed"] and r["replicate_vector_single_signed"] for r in rows)
    assert all(r["feature_sign_separates_tissue"] for r in rows)
