# N0346 — a filter whose output the held-out cohort helps choose, in a paper that says it doesn't

doi:10.3233/jad-191163 · *J. Alzheimers Dis.* 75:1273 (2020) · PMC7175937

Twenty-two microarray datasets over ten disorders, 2,879 subjects before quality control and 2,740 after.
Whole datasets are assigned to training or to an independent testing cohort — a stronger separation than most
studies in this audit, and deliberately so: the testing cohort contains disorders absent from training, to
test whether an Alzheimer's signature is disease-specific or just a marker of being unwell.

## The step

> Then, within each gender and disease diagnosis group of a dataset, probes above the "X" percentile of the
> log2 expression scale in over 80% of the samples were deemed "reliably detected".

> Any probe labelled as "reliably detected" in any group (based on gender and diagnosis) was taken forward for
> further analysis from all samples within that dataset.

and then the probes carried into the models are those common to **all processed datasets** — ten of which are
the independent testing cohort. A probe the testing cohort fails to detect is gone from the training data
before any model is built; a probe it does detect survives. The feature space of the published models is a
function of the held-out subjects' expression distributions. The filter reads no labels, so this is L2, not
L1; what leaks is which features exist.

The paper states the opposite as a design property:

> New subjects could be independently processed and predicted through the same classification models without
> using any prior knowledge on gene expression variation of the data used to develop the classification model
> and without making any alteration to the classification models itself.

The all-dataset intersection is prior knowledge of exactly that kind, and it is the one step in this pipeline
that a genuinely new subject could not reproduce. The YuGene transform the paper builds the pipeline around is
per-sample and does satisfy the claim; the detection filter does not. The inconsistency is visible in the
Methods without any code, and the authors released none.

## Why no A versus B was run

Four independent blockers, any one sufficient. They are in `meta.yaml` under `reason_codes`; the binding one
is the first.

**METHOD_UNDERSPECIFIED.** The threshold that defines the leaking step is written as the letter `"X"`:

> To account for the variation of redundant probes across different BeadArrays, the "X" percentile threshold
> value was manually adjusted until a variety of robust literature defined house-keeping genes were correctly
> defined as expressed or unexpressed in their corresponding gender groups

Neither the housekeeping genes nor the expected calls nor the resulting per-platform values are reported.
Both arms of the comparison would have to begin by inventing the number.

**ENV_FAIL.** `lumi` (RSN normalisation), `massiR` (sex prediction, which drives the grouping the filter is
computed within), `YuGene`, and the five platform annotation packages the pipeline names are not installed
here; the network-based outlier removal is given by citation only.

**COMPUTE.** "The least two variable important features were then iteratively removed, classification models
re-built, and logloss performance measures re-evaluated. This process was repeated through all available
baseline features" — for each of a thousand models per control definition, followed by an eight-dimensional
hyperparameter sweep. At roughly five thousand common probes that is on the order of a million XGBoost fits
per control definition before any tuning.

**RAW_MISSING.** E-TABM-940 (the ALS training dataset) is ArrayExpress-native and was not retrieved; GSE42057's
series matrix carries 12,531 of its platform's 54,675 probes because the submitters deposited a filtered table
and the paper processed the raw CEL files.

There is also a design question condition B would have had to answer and the paper never does: a probe common
to the training datasets may not be reliably detected, or even present, on a testing platform. The corrected
arm needs a stated rule for a feature a new platform does not measure, and the paper supplies none because it
never corrects the step.

## What *was* measured

The data were fetched and checked first. Nineteen of the twenty retrieved series matrices carry exactly the
probe count Table 1 records as that dataset's pre-QC "No. probes" — GSE63060 38,323, GSE63061 32,049,
GSE38484 48,743, GSE38481 24,526, GSE23848 48,701, GSE24427 (GPL96) 22,283, GSE59867 33,297, GSE6613 22,283,
GSE12288 22,283, GSE72267 22,277, GSE46097 22,277, GSE16214 54,675, GSE27383 54,675, GSE46449 54,675,
GSE54837 54,675, GSE41890 33,297, GSE42296 33,297, GSE54629 33,297, GSE74143 54,715 — so these are the arrays
the paper processed, and the blockers above are not a data problem.

The leaking step needs only the expression matrices, so its **footprint on the feature space** is measurable
even though the models are not. `footprint.py` computes each dataset's detected-probe set over a sweep of the
unreported threshold, then, within each platform family (so that probe identifiers are comparable without the
missing annotation packages), compares the probes common to every dataset of the family against the probes
common to the family's *training* datasets alone. The difference is the part of the feature space the held-out
cohort removed:

| platform family | train / test datasets | removed by the held-out datasets, X = 10 → 60 |
|---|---|---|
| GPL570 | 3 / 1 | 4.4% → 2.1% |
| GPL571 | 1 / 1 | 4.9% → 17.1% |
| GPL6244 | 1 / 3 | 3.9% → 25.1% |
| GPL96 | 1 / 2 | 8.6% → 20.3% |

Full numbers in `footprint.json`. These are **lower bounds**: the published pipeline intersects across all
twenty-two datasets in gene space, so a testing dataset on one platform also constrains the features available
from a training dataset on another, and the per-family view cannot see that. They are also feature-space
counts, not performance; no Delta is claimed for this paper and none is recorded.

The filter is applied here over each dataset as a single group, because the per-subject diagnosis and the
`massiR` sex prediction that define the paper's groups are not available. That makes it stricter than the
paper's union over gender-and-diagnosis groups, so both the "all" and the "train only" counts are floors — but
they are floors on the same footing in both arms, which is what the comparison between them needs.

## What this does and does not say about the paper

Nothing here impeaches the paper's conclusion, and it is worth being explicit about the direction. The
paper's finding is a *negative* one — that "AD versus healthy control" models generalise badly, 48.7%
sensitivity against an assumed 50% chance level, and that incorporating related disorders helps. A leak that
inflates apparent performance would have made that negative result harder to reach, not easier. The
correction, had it been affordable, would most likely have strengthened the paper's own argument rather than
weakened it.

What it does say is that a pipeline built and advertised for independent per-subject processing contains one
step that is not independent, and that the paper's Methods assert the opposite in the same section that
describes it.

「ほとんど変わらなかった」は手を抜いてよい理由にはならない。正しい手順を踏もう。
