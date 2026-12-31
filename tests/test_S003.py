"""S003 is the audit's negative control, so the one claim that could overturn it is tested here.

The leave-one-patient-out loop refits the scaling and the HOSVD on the sub-tensor without the held-out patient,
but reads that patient's own vector from the unscaled full tensor. The verdict LEAK_ABSENT depends on that being
harmless, which holds only because every step of the released scaling is a division by a positive scalar and the
projection is l2-normalised straight afterwards. If either premise broke, the training features and the test
feature would be on different scales and the E5 verdict would need revisiting.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/data/rba4/src/S003/DeCET/DeCET_core_scripts")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pytestmark = pytest.mark.skipif(not SRC.exists(), reason="the authors' clone is not on this machine")
PC = None


def _pc():
    global PC
    if PC is None:
        PC = _load(ROOT / "studies/S003/projection_check.py", "s003_projection_check")
    return PC


def test_a_positive_rescaling_of_the_held_out_patient_changes_no_feature():
    for seed in range(3):
        r = _pc().one(shape=(2, 5, 3, 40), seed=seed)
        assert r["max_abs_difference"] < 1e-12, r
        assert r["projection_is_unit_norm"] < 1e-12, r


def test_the_released_scaling_keeps_the_tensor_non_negative():
    # the premise that makes the scalars positive: DeCET_get_data_tensor.py clamps at zero
    assert _pc().one(shape=(2, 5, 3, 40), seed=0)["training_tensor_is_non_negative"]


def test_the_location_factor_is_orthonormal():
    rng = np.random.default_rng(0)
    t = np.abs(rng.lognormal(0.0, 1.0, (2, 5, 3, 40)))
    u = _pc().hosvd_location_factor(t)
    k = u[:, :10]
    assert np.allclose(k.T @ k, np.eye(10), atol=1e-10)


def test_a_sign_flip_would_not_cancel():
    """The guard the clamp provides: a negative scalar survives l2-normalisation, so positivity is load-bearing."""
    rng = np.random.default_rng(1)
    t = np.abs(rng.lognormal(0.0, 1.0, (2, 5, 3, 40)))
    u = _pc().hosvd_location_factor(t)
    s = t[:, 4, :, :]
    a = _pc().normalised_projection(s, u)
    b = _pc().normalised_projection(-s, u)
    assert np.abs(a - b).max() > 1.0
