"""N0346: the detection filter's rule, and that the fetched arrays are the ones Table 1 describes.

No model was fitted for this study (see studies/N0346/notes.md and meta.yaml: METHOD_UNDERSPECIFIED,
ENV_FAIL, COMPUTE, RAW_MISSING), so there is no pipeline module. What there is - the reimplementation of the
leaking step and the footprint it leaves on the feature space - is imported at module level and tested here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "studies/N0346")]

import footprint  # noqa: E402
from footprint import RAW, SETS, TRUNCATED, detected, read_matrix  # noqa: E402

#: Table 1's pre-quality-control probe count for each dataset, as the paper prints it
TABLE1_PROBES = {
    "GSE63060": 38323, "GSE63061": 32049, "GSE38484": 48743, "GSE38481": 24526, "GSE23848": 48701,
    "GSE24427-GPL96": 22283, "GSE59867": 33297, "GSE6613": 22283, "GSE12288": 22283, "GSE72267": 22277,
    "GSE46097": 22277, "GSE16214": 54675, "GSE27383": 54675, "GSE46449": 54675, "GSE54837": 54675,
    "GSE41890": 33297, "GSE42296": 33297, "GSE54629": 33297, "GSE74143": 54715,
}
FOOTPRINT = ROOT / "studies/N0346/footprint.json"


def test_the_filter_is_the_papers_rule():
    """Above the X percentile of the log2 expression scale in over 80% of the samples.

    The percentile is taken over every value of the matrix handed to the filter, which is how "the X
    percentile of the log2 expression scale" reads; the four informative rows below sit above or below it and
    the sixteen filler rows fix where it falls, so the test does not depend on that choice silently.
    """
    filler = np.linspace(0.0, 9.0, 160).reshape(16, 10)   # puts the 50th percentile between 1 and 10
    M = np.vstack([filler,
                   [[10.0] * 10],                  # always high -> detected
                   [[1.0] * 10],                   # always low -> never detected
                   [[10.0] * 7 + [1.0] * 3],       # high in 70% of samples -> below the 80% requirement
                   [[10.0] * 9 + [1.0]]])          # high in 90% -> detected
    assert 1.0 < np.percentile(M, 50) < 10.0
    assert list(detected(M, 50)[16:]) == [True, False, False, True]


def test_the_eighty_percent_boundary_is_strict():
    M = np.vstack([np.linspace(0.0, 9.0, 160).reshape(16, 10),
                   [[10.0] * 8 + [1.0] * 2],       # exactly 80% is not "over 80%"
                   [[10.0] * 9 + [1.0]]])
    assert list(detected(M, 50)[16:]) == [False, True]


def test_a_higher_threshold_can_only_shrink_the_detected_set():
    rng = np.random.default_rng(0)
    M = rng.normal(8, 2, size=(500, 40))
    sets = [set(np.flatnonzero(detected(M, x))) for x in (10, 20, 30, 40, 50, 60)]
    for a, b in zip(sets, sets[1:]):
        assert b <= a


def test_every_dataset_is_assigned_to_exactly_one_arm():
    assert set(SETS) == set(TABLE1_PROBES) | {"GSE42057"}
    assert all(v[0] in ("train", "test") for v in SETS.values())
    assert sum(v[0] == "test" for v in SETS.values()) == 11
    assert TRUNCATED == {"GSE42057"}


@pytest.mark.skipif(not RAW.exists(), reason="series matrices not downloaded")
@pytest.mark.parametrize("name", sorted(TABLE1_PROBES))
def test_fetched_array_has_the_probe_count_table_1_records(name):
    f = RAW / f"{name}_series_matrix.txt.gz"
    if not f.exists():
        pytest.skip(f"{name} not downloaded")
    probes, M = read_matrix(f)
    assert len(probes) == TABLE1_PROBES[name], (name, len(probes))
    assert M.shape[0] == len(probes)


@pytest.mark.skipif(not FOOTPRINT.exists(), reason="footprint.py not run")
def test_the_held_out_datasets_only_ever_remove_probes():
    """Intersecting over more datasets cannot add a probe, so common(all) is a subset of common(train)."""
    d = json.loads(FOOTPRINT.read_text())
    assert d["families"], "no platform family had both a training and a testing dataset"
    for plat, fam in d["families"].items():
        assert fam["train"] and fam["test"], plat
        for x, r in fam["by_percentile"].items():
            assert r["n_in_all_not_in_train"] == 0, (plat, x)
            assert r["n_common_all"] <= r["n_common_train_only"], (plat, x)
            assert (r["n_common_train_only"] - r["n_common_all"]
                    == r["n_removed_by_the_testing_datasets"]), (plat, x)
            assert r["n_removed_by_the_testing_datasets"] > 0, (plat, x)


@pytest.mark.skipif(not FOOTPRINT.exists(), reason="footprint.py not run")
def test_no_performance_figure_is_recorded_for_this_study():
    """The footprint is a feature-space count. If a Delta ever appears here it is a mistake."""
    d = json.loads(FOOTPRINT.read_text())
    assert d["n_selected_all_samples"] is None and d["n_selected_A"] is None
    assert "no performance figure" in d["note"]
    meta = (ROOT / "studies/N0346/meta.yaml").read_text()
    assert "Not assessable" in meta and "METHOD_UNDERSPECIFIED" in meta
