# N0239 — Blood RNA signatures predict recent tuberculosis exposure in mice, macaques and humans

*Scientific Reports* 10:16906 (2020), doi:10.1038/s41598-020-73942-z, PMC7547102.
Released code: <https://github.com/remi10001/TB> (cloned to `/data/rba4/src/N0239/TB-master`).

## Verdict in one line

The leak is real and documented at E1, but **the paper reports no out-of-sample estimate for this target at
all**: the only number is the Random Forest's own out-of-bag vote AUC. Recorded as **NO_CV_METRIC**; A0
reproduces it (0.9906 against the published 0.99) and no A/B/C/K condition is defined.

## The target

Section 5 of the analysis plan picks the representative target: the abstract carries no performance value, so
the target is the first task in Results — predicting early (30–60 days) versus late (90–150 days) infection in
mouse blood, Fig. 1C, GSE124688:

> we could predict early versus late infection time period with 0.99 area under the curve (AUC) (95% CI
> 0.96–1.00, P = 1.6 × 10⁻⁵; 87.5% sensitivity, 91.7% specificity for early infection; Fig. 1C)

26 arrays are deposited; 20 are infected mice (8 early, 12 late) and 6 are naive controls, which the
classification task excludes (`mouse.table.class` in the notebook keeps only the infected animals).

## The leak

L2, evidence level E1 (the paper states it and the released code confirms it). Methods > Microarray data
pre-processing:

> Illumina BeadStudio/GenomeStudio software was used to subtract background and scale average signal intensity
> for each sample to the global median average intensity across all samples.

> Probes with a detection P value ≤ 0.01 in at least 10% of mice were filtered for analysis. Thereafter R
> scripts were used to quantile normalize the data, set all values < 10 to 10 and log2 transform the data.
> Probes were filtered by two-fold change in expression from the median in at least 10% of samples.

Four fitted, all-sample steps: the global median each array is scaled to, the quantile reference distribution,
the detection-P prevalence filter and the two-fold-from-median variability filter. None of them uses the
labels, so this is L2, not L1 — which corrects the triage row's note that "probe selection was restricted to
the training set". There is no training set.

## Why no A/B/C/K condition

Methods > Machine learning predictions:

> For predicting time since infection in mice, we used the Random Forest algorithm in R with default parameter
> values. Out-of-bag predictions were used to estimate model accuracy, which corresponds approximately to
> threefold cross-validation.

The released notebook agrees: cell 23 is `mouse.rf.class = randomForest(stage ~ ., data = mouse.table.class)`
and cell 24 takes the ROC of `mouse.rf.class$votes[,2]`. There is no held-out set and no cross-validation
wrapping the pipeline, so there is no held-out sample against which the fit scope of the normalisation could
be varied. Constructing one would mean inventing a split the authors did not use, which the brief forbids and
which would make A, B and the published value incomparable. The parenthetical "corresponds approximately to
threefold cross-validation" is the authors' intuition about the out-of-bag bootstrap, not a cross-validation
of the preprocessing: the probe filters and the quantile reference are fitted once, before any bootstrap
resample is drawn, so every tree's out-of-bag sample has already contributed to them.

Note also that out-of-bag voting makes the leak partly self-cancelling here for a different reason: each
tree's out-of-bag score comes from a model that never saw that mouse's *labels*, while all 20 mice shaped the
feature space. That is exactly the configuration the audit wants to quantify — and exactly the one in which a
delta cannot be computed without a second, invented design.

## A0: reproducing the published number

`run.py` re-implements the released R cell 15 and cell 23 in Python:

| step | implementation |
|---|---|
| input | the GSE124688 series-matrix VALUE column, i.e. the BeadStudio average signal already scaled to the global median (the notebook reads the same quantity) |
| detection-P filter | Detection Pval columns from `GSE124688_non-normalized.txt.gz`, which the series matrix omits; probe kept if P ≤ 0.01 in ≥ 10 % of the 26 arrays |
| quantile normalisation | `preprocessCore::normalize.quantiles` reimplemented as the mean of the sorted columns, over all 26 arrays |
| floor and log | `x[x < 10] = 10`, then `log2(x + 1)` |
| variability filter | kept if `abs(x − median_row) ≥ 1` (two-fold on the log2 scale) in ≥ 10 % of arrays |
| model | `RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, bootstrap=True, oob_score=True)`, the R `randomForest` classification defaults; score = `oob_decision_function_[:,1]`, positive class "early" |
| repetitions | 10 seeds (the forest is stochastic; plan §6) |

1650 probes survive the two filters.

| quantity | published | A0 (mean of 10 forests) |
|---|---|---|
| AUC | 0.99 | **0.9906** (range 0.9896–1.0000) |
| sensitivity (early) | 0.875 | 0.888 |
| specificity | 0.917 | 0.950 |

|0.9906 − 0.99| = 0.1 pp ⇒ **reproduced** by plan §7. Fidelity **F2** (the authors' data, reimplemented from
the text and the released notebook; the preprocessing is deterministic, only the forest is seeded).

No `results/reproduction/N0239_metrics.tsv` is written: the audit's metrics contract requires conditions A and
B to be present with the same seeds, and asserting them here would be a fiction. The ten A0 forests go to
`results/reproduction/N0239_a0.tsv` with `reason_code = NO_CV_METRIC`, and the per-mouse out-of-bag predictions
to `results/predictions/N0239.tsv.gz`.

## Other tasks in the paper

Recorded in `meta.yaml` under `other_targets_considered`, not substituted:

* **Macaque (Fig. 2A)** does have a 70/30 split with ninefold cross-validation, but its preprocessing is given
  only as "performed as previously described²⁵" and the deposited GSE84152 matrix is already normalised, so
  the input to the step in question is not retrievable (RAW_MISSING + METHOD_UNDERSPECIFIED).
* **Human GC6-74 (Fig. 3C)** has a training/test split with tenfold cross-validation *and* a quantile
  normalisation that spans it — a genuinely assessable L2 path. It is not the plan's representative target
  (the mouse task comes first in Results), and §5 allows moving on only when a target's data cannot be
  obtained, not when its metric is unsuitable. Flagged for the coordinator in case the plan is amended; it
  would be the natural follow-up commission for this paper.

## Paths

| what | where |
|---|---|
| prepare | `/home/ubuntu/rba-experiments4/studies/N0239/prepare.py` |
| run (A0 only) | `/home/ubuntu/rba-experiments4/studies/N0239/run.py` |
| metadata | `/home/ubuntu/rba-experiments4/studies/N0239/meta.yaml` |
| results | `/home/ubuntu/rba-experiments4/studies/N0239/results.json` |
| metrics (A0 only) | `/home/ubuntu/rba-experiments4/results/reproduction/N0239_a0.tsv` |
| predictions | `/home/ubuntu/rba-experiments4/results/predictions/N0239.tsv.gz` |
| processed input | `/data/rba4/processed/N0239/{value.pkl,raw.pkl,detp.pkl,pheno.tsv}` |
| raw | `/data/rba4/raw/N0239/` |
| authors' code | `/data/rba4/src/N0239/TB-master/` |
