"""S003: the one loose end in the leave-one-patient-out loop, checked numerically.

`classification_cross_validation.py` refits the scaling and the HOSVD on the sub-tensor that excludes the
held-out patient (lines 229-248), but reads the held-out patient's own vector straight from the unscaled full
tensor (line 276) and never passes it through `scale_function`. Read quickly that looks like an inconsistency
between the training features and the test feature. It is not, and the reason is that every step of
`MOR_scaling_ChIPseq.scale_function` is a division of one sample's whole location vector by a positive scalar
(line 29 per sample, line 36 per assay), while the projection is scaled to unit l2-norm per condition and assay
immediately afterwards (lines 281-282). A positive scalar therefore cancels exactly.

This script checks the claim rather than asserting it: it takes the authors' own scale_function, builds the
training factor the way HOSVD does, and verifies that multiplying the held-out patient's slice by arbitrary
positive per-(condition, assay) scalars leaves the normalised projection unchanged. It also checks the premise
that the data are non-negative, which is what makes the scalars positive: DeCET_get_data_tensor.py line 410
clamps the tensor at zero ("Set resulting negative entries to zero").

Not a conditions run. S003 has no leak to correct; see meta.yaml and notes.md.
"""
import io, json, sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
import torch

SRC = Path("/data/rba4/src/S003/DeCET/DeCET_core_scripts")
sys.path.insert(0, str(SRC))
from MOR_scaling_ChIPseq import scale_function          # the authors' own code, unmodified

N_PROJ = 10                                             # the value the paper's classifier uses


def hosvd_location_factor(t):
    """The mode-3 (location) factor of the HOSVD, the only one the out-of-sample projection uses.

    classification_cross_validation.py gets it from torch.symeig of the mode-3 Gram matrix; that function was
    removed after PyTorch 1.8, so the equivalent left singular vectors of the mode-3 unfolding are used here.
    """
    a = t.reshape(-1, t.shape[3])                       # (condition*patient*assay) x location
    return np.linalg.svd(a, full_matrices=False)[2].T   # location x components, orthonormal columns


def normalised_projection(slice_, U, n_proj=N_PROJ):
    """Lines 276-283: project, truncate, and scale to unit l2-norm per condition and assay."""
    p = slice_ @ U[:, :n_proj]
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def one(shape=(2, 7, 3, 60), seed=0, n_proj=N_PROJ):
    rng = np.random.default_rng(seed)
    t_full = np.abs(rng.lognormal(0.0, 1.0, shape))     # non-negative, as line 410 guarantees
    test_pt = shape[1] - 1
    tr = [j for j in range(shape[1]) if j != test_pt]

    t = torch.tensor(t_full[:, tr, :, :].copy())
    with redirect_stdout(io.StringIO()):                # scale_function prints every scalar
        t = scale_function(t)
    U = hosvd_location_factor(t.numpy())

    plain = normalised_projection(t_full[:, test_pt, :, :], U, n_proj)
    # arbitrary positive per-(condition, assay) scalars, the only kind scale_function can apply
    k = rng.uniform(0.01, 100.0, (shape[0], shape[2], 1))
    scaled = normalised_projection(t_full[:, test_pt, :, :] * k, U, n_proj)
    return dict(seed=seed, max_abs_difference=float(np.abs(plain - scaled).max()),
                scalars_spanned=[float(k.min()), float(k.max())],
                training_tensor_is_non_negative=bool((t.numpy() >= 0).all()),
                projection_is_unit_norm=float(np.abs(np.linalg.norm(plain, axis=-1) - 1).max()))


def main():
    runs = [one(seed=s) for s in range(5)]
    out = dict(claim=("scaling the held-out patient's slice by any positive per-(condition, assay) scalar leaves "
                      "the l2-normalised projection onto the training location vectors unchanged, so reading it "
                      "from the unscaled full tensor at line 276 changes no feature"),
               n_proj=N_PROJ, runs=runs,
               worst_max_abs_difference=max(r["max_abs_difference"] for r in runs),
               all_non_negative=all(r["training_tensor_is_non_negative"] for r in runs))
    Path(__file__).with_name("projection_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
