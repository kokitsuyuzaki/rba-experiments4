"""Shared loading for the figures: every figure reads the aggregated tables, never a study directory."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results/tables"
FIG = ROOT / "manuscript/figures"

#: the preprocessing family a stage name belongs to, for the per-step figures
STEP_FAMILY = {
    "select": "supervised selection", "select2": "supervised selection", "screen": "supervised selection",
    "cox": "supervised selection", "limma": "supervised selection", "de": "supervised selection",
    "lasso": "supervised selection", "rfe": "supervised selection", "mrmr": "supervised selection",
    "variance": "unsupervised filter", "mad": "unsupervised filter", "filter": "unsupervised filter",
    "scale": "scaling", "standardise": "scaling", "minmax": "scaling", "quantile": "scaling",
    "vst": "scaling", "norm": "scaling", "log": "scaling",
    "combat": "batch correction", "sva": "batch correction", "harmonise": "batch correction",
    "pca": "decomposition", "svd": "decomposition", "nmf": "decomposition", "tucker": "decomposition",
    "cp": "decomposition", "ica": "decomposition", "feat": "decomposition", "autoencoder": "decomposition",
    "smote": "resampling", "oversample": "resampling", "adasyn": "resampling",
    "impute": "imputation", "knnimpute": "imputation",
    "tuning": "model selection", "choice": "model selection", "model": "model selection",
    "bin": "discretisation", "discret": "discretisation",
    "balance": "resampling", "qnorm": "scaling", "pergene": "scaling",
    "detect": "unsupervised filter", "coexp": "unsupervised modules",
    "ucox": "supervised selection", "both": "several steps at once",
    # short names the study implementations use, resolved against their own pipeline code
    "over": "resampling",              # P0798 RandomOverSampler
    "var": "unsupervised filter",      # P0798 remove_low_variance
    "presence": "unsupervised filter", # N0097 detection/presence filter
    "pcut": "supervised selection",    # N0097 p-value cutoff
    "zscore": "scaling",               # N0080, N0089
    "lam": "model selection",          # N0080 LASSO penalty chosen on the reported folds
    "epoch": "model selection",        # N0089 training epoch chosen on the reported folds
    "ate": "supervised selection",     # N0068 causal average-treatment-effect feature ranking
    "sel": "supervised selection",     # N0084 elastic-net variable selection
    "shap": "supervised selection",    # P0085 SHAP-based feature ranking
    "normalize": "scaling",            # N0061
    "zbatch": "scaling",               # N0119 per-batch standardisation
    "rma": "scaling",                  # N0119 robust multi-array average across all arrays
    "batch": "batch correction",       # N0119 removeBatchEffect across all arrays
}

#: metric families on a bounded 0-1 scale, where a difference can be stated in points of the metric. An
#: unbounded error (years, weeks, counts) has no such unit, so it is left out of the per-step comparison
#: rather than multiplied by a hundred and presented beside a percentage point.
BOUNDED = {"accuracy", "auroc", "cindex", "mcc", "correlation"}

#: conditions that move more than one step, and so belong to the interaction analysis, not the per-step one
MULTI = {"several steps at once"}

#: (study, step) pairs whose batch correction was handed the outcome as a covariate of its own design matrix.
#: Such a step is fitted on the inputs of every sample AND told every sample's class, so grouping it with
#: scaling and normalisation -- steps that never see a label -- would put the two largest effects in this audit
#: on the wrong side of the split the per-step analysis turns on. Each pair is read off the study's own record:
#:   N0203  KnowSeq batchEffectRemoval(method = "sva") with design model.matrix(~labels) over all 602 samples;
#:          studies/N0203/notes.md classifies it "L2 with an L1 component" for exactly this reason.
#:   N0061  sva::ComBat(..., mod = model.matrix(~subtype_group)) over all 378 samples; the study also runs the
#:          same correction over all samples WITHOUT the labels, which is worse than fitting in-fold, so the
#:          label in the design and not the scope of the fit is what the effect is.
#:   N0464  sva::ComBat with the AS/Control grouping variable as a covariate over all 168 merged samples, which
#:          the Methods state outright. This study runs the same three arms and gets the same ordering: 0.958
#:          with the labels, 0.947 in-fold, 0.944 all-sample without them. The effect is 1.3 AUROC points
#:          rather than tens, because the corrected arm is already at 0.947 -- the direction repeats across
#:          all three papers, the size does not.
LABEL_AWARE = {("N0203", "sva"), ("N0061", "combat"), ("N0464", "combat")}


def sees_labels(study_id: str, step: str, family: str) -> bool:
    """Whether the fitted step was allowed to see the outcome of the samples it was fitted on."""
    return family in {"supervised selection", "model selection"} or (study_id, step) in LABEL_AWARE


def step_family(condition: str) -> str:
    """Map a C_<stage> or K_<stage> condition name to a preprocessing family.

    The stage name is matched whole first, so a short key such as `de` cannot capture `detect`;
    only then is a substring allowed, and only for keys of three characters or more.
    """
    stage = condition.split("_", 1)[1].lower() if "_" in condition else condition.lower()
    if stage in STEP_FAMILY:
        return STEP_FAMILY[stage]
    for key, fam in STEP_FAMILY.items():
        if len(key) >= 3 and key in stage:
            return fam
    return "other"


def primary() -> pd.DataFrame:
    """One row per paper: the comparison fixed by the plan's primary-target rule."""
    p = pd.read_csv(T / "primary.tsv", sep="\t")
    return p[p.is_primary == 1].copy() if "is_primary" in p else p


def performance() -> pd.DataFrame:
    return pd.read_csv(T / "performance.tsv", sep="\t")


def ablation() -> pd.DataFrame:
    a = pd.read_csv(T / "ablation.tsv", sep="\t")
    if len(a):
        a["family"] = a.condition.map(step_family)
        # core.run_conditions: C_<stage> corrects that one stage and leaves the rest leaking;
        # K_<stage> leaves only that stage leaking and corrects the rest
        a["kind"] = np.where(a.condition.str.startswith("C_"), "one step corrected", "one step leaking")
    return a


def studies() -> pd.DataFrame:
    return pd.read_csv(T / "studies.tsv", sep="\t")


def summary() -> dict:
    f = T / "summary.json"
    return json.loads(f.read_text()) if f.exists() else {}


def pp(delta, family: str) -> float:
    """Accuracy-family differences are reported in percentage points; everything else on its own scale."""
    return delta * 100 if family == "accuracy" else delta


def unit(family: str) -> str:
    return "percentage points" if family == "accuracy" else "units of the metric"


def annotate_n(ax, n, where=(0.98, 0.02)):
    ax.text(*where, f"n = {n}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")
