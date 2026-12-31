# N0097 — an isolated unsupervised path, and a reporting-level cutoff that turns out to carry everything

The prediction of interferon treatment effects based on time series microarray gene expression profiles.
*Journal of Translational Medicine* 2008; doi:10.1186/1479-5876-6-44; PMC2546378.

## Why this paper was worth running

The feature selection *is* inside the leave-one-out fold. The paper says so and the wording is specific:

> "At each time of leave-one-out cross-validation, we used the data of N-1 patients to build a model"
> — Methods / Time-dependent diagnostic model

That is unusual for 2008, and it is what makes the paper useful here: with the supervised step handled
correctly, the two remaining paths are isolated and can be attributed without the usual confounding.

* **L2** — quantile normalisation of all 348 arrays and the presence filter, both fitted before the
  leave-one-out loop:
  > "First, we normalized the data of total 348 microarrays using quantile method and log2-trasformed
  > them. Only probes that were present in at least 75% microarrays with log2 intensities greater than 7
  > were kept for further analysis." — Methods / Data preprocessing
* **L6** — the differential-expression P-value cutoff, chosen on the whole cohort and then reported:
  > "To balance the numbers of differentially expressed genes in different groups, P values given to
  > identify differentially expressed genes in all patients, AA patients and CA patients were 0.00001,
  > 0.001 and 0.0001, respectively." — Results / Time-dependent diagnostic model
  > "In the preliminary research, we found that the numbers of differentially expressed genes in all
  > patients, AA patients and CA patients under the same cut-off P value were quite different." — ibid.

Evidence level **E1** for both: stated in the paper's own words.

Every condition keeps the four-test voting selection inside the fold. That is the point of this study,
and it holds in A, in B and in all six per-step conditions.

## Data

GSE7123: 397 arrays, 69 patients, six time points (days 0, 1, 2, 7, 14, 28). 58 patients have all six
(348 arrays), which is the paper's cohort. The response labels derived from the GEO `Resp` field
(Marked or Intermediate = good, Poor = poor) reproduce the paper's counts exactly: **CA 17 good / 13
poor, AA 19 good / 9 poor**. The deposited series matrix is MAS5 per-array signal, so the quantile
normalisation and the presence filter can be applied exactly as described.

## Reproduction

No code was released. The pipeline is reimplemented from the text, so the fidelity is **F3** — F2 with
declared assumptions on the undocumented settings. Three checks anchor it:

| check | published | here |
|---|---|---|
| probe sets kept by the presence filter | "approximately 13620" | **13640** |
| differentially expressed probes, CA, day 1, cutoff 1e-4 | "30 differentially expressed genes or probes on day one" | **32** (s0 = 0) |
| CA accuracy and confusion matrix (Table 1) | 1.000, [[17,0],[0,13]] | **1.000, [[17,0],[0,13]]** |

The CA arm reproduces exactly, confusion matrix included, which is strong evidence that the pipeline is
the paper's. The AA arm does not: **0.714 against the published 0.857**, a 14.3 pp gap, i.e. four
misclassified patients against two. The gap is unexplained and has not been tuned away.

Assumptions, all recorded in `pipeline.py`:

* **C4.5** is not available; `DecisionTreeClassifier(criterion="entropy")` stands in for it, with
  `min_samples_leaf=2`, which is C4.5's own `-m 2` default. `min_samples_leaf=1`, scikit-learn's default,
  is reported as a declared sensitivity (`A_leaf1`, `B_leaf1`): it leaves CA at 1.000 but drops AA to
  0.607, so the AA arm is sensitive to the leaf size and the CA arm is not.
* **SAM** is computed from the t distribution with the exchangeability factor **s0 = 0**. samr's own
  `est_s0` is implemented and reported alongside, but it is far more conservative than the paper's own
  counts allow: at the CA day-1 cutoff it yields 10 differentially expressed probes against the paper's
  30, while s0 = 0 yields 32. Both sets of DE counts are in `results.json`
  (`n_de_per_day_s0_zero`, `n_de_per_day_samr_s0`).
* The **inner** cutoff selection of the corrected conditions uses 5-fold rather than leave-one-out cross
  validation, purely for runtime: an inner leave-one-out multiplies the cost of every corrected
  condition by about seven and did not fit this audit's compute budget. This makes the corrected
  conditions noisier than the paper's own scheme would be, so **the L6 cost measured below is an upper
  bound** (see the cutoff curve, which is computed with a true inner leave-one-out).

## Conditions

Leave-one-out over the patients of each group, one repeat (deterministic pipeline, plan §6). The folds
are built so that a leaky stage sees all 58 patients — all 348 arrays, as the paper's preprocessing did —
while the training set holds only the evaluated group's patients.

### African-American patients (the declared primary task, n = 28, 19 good / 9 poor)

| condition | accuracy | AUROC | MCC | confusion (true × predicted) |
|---|---|---|---|---|
| A | 0.7143 | 0.722 | 0.487 | [[12,7],[1,8]] |
| B | 0.6786 | 0.500 | 0.000 | [[19,0],[9,0]] |
| C_quantile | 0.7143 | 0.743 | 0.487 | [[12,7],[1,8]] |
| C_presence | 0.7143 | 0.763 | 0.487 | [[12,7],[1,8]] |
| C_pcut | 0.6786 | 0.500 | 0.000 | [[19,0],[9,0]] |
| K_quantile | 0.6786 | 0.500 | 0.000 | [[19,0],[9,0]] |
| K_presence | 0.6786 | 0.500 | 0.000 | [[19,0],[9,0]] |
| K_pcut | 0.7143 | 0.763 | 0.487 | [[12,7],[1,8]] |
| D (day 0 only, in-fold selection, published cutoff) | 0.5000 | 0.456 | −0.084 | [[11,8],[6,3]] |

**Δ (A − B) = +0.0357 accuracy, 95% paired-bootstrap CI (−0.250, +0.286).** Interaction 0.

### Caucasian-American patients (n = 30, 17 good / 13 poor)

| condition | accuracy | AUROC | MCC | confusion |
|---|---|---|---|---|
| A | 1.0000 | 1.000 | 1.000 | [[17,0],[0,13]] |
| B | 0.7000 | 0.765 | 0.527 | [[8,9],[0,13]] |
| C_quantile | 1.0000 | 1.000 | 1.000 | [[17,0],[0,13]] |
| C_presence | 1.0000 | 1.000 | 1.000 | [[17,0],[0,13]] |
| C_pcut | 0.7667 | 0.824 | 0.618 | [[10,7],[0,13]] |
| K_quantile | 0.7333 | 0.794 | 0.573 | [[9,8],[0,13]] |
| K_presence | 0.7000 | 0.765 | 0.527 | [[8,9],[0,13]] |
| K_pcut | 1.0000 | 1.000 | 1.000 | [[17,0],[0,13]] |
| D | 0.6333 | 0.631 | 0.261 | [[11,6],[5,8]] |

**Δ (A − B) = +0.300 accuracy, 95% paired-bootstrap CI (+0.133, +0.467).** Interaction +0.067.

## What each per-step condition contributed

The attribution is unambiguous and the same in both groups:

* **The two L2 paths contribute nothing.** Correcting the quantile normalisation alone (`C_quantile`) or
  the presence filter alone (`C_presence`) leaves the accuracy exactly at A in both groups — 0.7143 and
  1.0000, confusion matrices included. Conversely, adding either one back to a corrected run
  (`K_quantile`, `K_presence`) recovers almost nothing: AA stays at B, CA moves from 0.700 to 0.733 for
  the quantile step and not at all for the presence filter. This is a clean negative result on the path
  the triage flagged: for a per-array MAS5 signal with 348 arrays, who is in the normalisation set does
  not matter.
* **The L6 path carries the whole effect.** `C_pcut` — the only change being that the cutoff is chosen
  inside the fold — lands on B in AA (0.6786) and most of the way to it in CA (0.7667); `K_pcut` — a
  corrected run whose only leak is the published cutoff — recovers all of A in both groups (0.7143,
  1.0000). The per-condition confusion matrices are identical to A's.

The cutoff sweep explains why. Condition A was rerun at each of the four candidate cutoffs:

| cutoff | AA accuracy | CA accuracy |
|---|---|---|
| 1e-5 | 0.6786 | 0.5333 |
| 1e-4 | 0.6786 | **1.0000** (published for CA) |
| 1e-3 | **0.7143** (published for AA) | 0.7000 |
| 1e-2 | 0.7143 | 0.7000 |

The published cutoff is the best value of the grid in both groups, and in CA it is the *only* value that
gives a perfect classification — 1.000 against 0.533, 0.700 and 0.700. The paper's own account of how the
cutoffs were set ("in the preliminary research... to balance the numbers of differentially expressed
genes") is a whole-cohort choice, and the reported accuracies are the accuracies at the chosen value.

A true inner leave-one-out, fitted on each whole group, does pick the published cutoff in both groups
(AA: [0.679, 0.679, 0.714, 0.714] → 1e-3; CA: [0.533, 1.000, 0.700, 0.700] → 1e-4). So the published
cutoff is *recoverable* honestly from the group as a whole; what the corrected conditions show is that it
is not reliably recoverable from 27 or 29 patients at a time. Part of the 23 pp that `C_pcut` costs CA is
therefore the extra noise of the cheaper 5-fold inner scheme, and the L6 figures should be read as upper
bounds.

## Conclusion

* **Primary task (AA): Inconclusive** (plan §9). Two independent grounds: the reproduction of the
  published value failed (0.714 against 0.857, 14.3 pp, `not_reproduced`), and the Δ confidence interval
  is 54 pp wide and includes zero. With 28 patients, one patient is 3.6 pp; nothing smaller than about a
  quarter of the cohort is measurable here.
* **CA arm: Attenuated, strongly.** That arm reproduces the published result exactly, and correcting the
  order of operations takes it from 1.000 to 0.700 — Δ = +30 pp with a CI that excludes zero. The claim
  that the model "could correctly predict all Caucasian American patients' treatment effects at very
  early time point" does not survive choosing the cutoff inside the fold: nine of the seventeen good
  responders are then called poor.
* Both arms sit near or below their base rates once corrected. AA's B is the degenerate majority-class
  predictor (19/28 = 0.679, AUROC 0.500, MCC 0); CA's B keeps all 13 poor responders but misses nine of
  seventeen good ones. The honest day-0 baseline D is worse still (0.500 and 0.633).

## Compute

28 condition jobs (8 conditions + a 4-point cutoff sweep + 2 leaf-size sensitivities, per group) on three
workers, 5 to 30 minutes each; about 2 hours in total on a machine at load ~180. `N_JOBS = 3` rather than
6 because three other studies were holding workers.

`logs/N0097_run.log` contains interleaved debris from an earlier run of the same script that was stopped
and whose log file was then truncated under it, so a few duplicate lines in that log carry stale values.
`results.json` and `results/reproduction/N0097_metrics.tsv` are the authoritative outputs.

## Paths

```
studies/N0097/prepare.py     GSE7123 series matrix -> /data/rba4/processed/N0097/{mas5.npy,probes.npy,patients.csv,days.csv}
studies/N0097/pipeline.py    QuantileNorm, PresenceFilter, est_s0, vote_pvalues, vote_mask, C45Chain
studies/N0097/run.py         A, B, C_*, K_*, the cutoff sweep, the leaf-size sensitivity, D
studies/N0097/results.json
tests/test_N0097.py          contract of the four custom steps and of the chained tree
results/reproduction/N0097_metrics.tsv
results/predictions/N0097_AA.tsv.gz, results/predictions/N0097_CA.tsv.gz
```
