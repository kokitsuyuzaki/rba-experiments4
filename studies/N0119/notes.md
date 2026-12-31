# N0119 — RMA across a blinded challenge's training and test arrays

Transcriptomic signatures of gestational age (DREAM Preterm Birth Prediction Challenge, sub-challenge 1).
*Cell Reports Medicine* 2021; doi:10.1016/j.xcrm.2021.100323.

## Why this is a clean case

The genuine input is 735 pre-normalisation CEL files (GSE149440, Affymetrix HTA 2.0, Detroit cohort,
149 individuals, gestational age at draw 9.1–40.3 weeks). The challenge's split is 367 training / 368
test, patient-level — **no individual appears in both halves** — and the test gestational ages were
blinded to the participants, so there is no supervised leak to disentangle. What was shared was the
*expression matrix*, already normalised across both halves:

> "ENTREZID gene level expression summaries were obtained with Robust Multi-array Average (RMA)
> implemented in the oligo package using suitable chip definition files from
> http://brainarray.mbni.med.umich.edu." — Quantification and statistical analysis

> "Since samples in the Detroit cohort were profiled in several batches, correction for potential batch
> effects was performed using the removeBatchEffect function of the limma package in Bioconductor." — ibid.

> "Transcriptomic gene expression data were made available to participants for both the training and
> test sets." — ibid.

RMA is by construction a multi-array method, and GEO distributes one 32,830 × 735 matrix for the series,
so the quantile reference and the probe-level median polish were estimated from all 735 arrays at once.
**L2, evidence level E1.**

A note on the triage: the quotation the triage row carried ("Cross-study/platform analyses … quantile
normalizing data across all samples") is about the cross-platform Detroit + Calgary analyses, which are a
different part of the paper. `meta.yaml` has been corrected to quote the three sentences above, which are
the ones that bear on sub-challenge 1.

A third L2 path was found while reading the description of the winning model and is included here:

> "Team 1: The first-ranked team in this sub-challenge (authors B.A.P. and I.C.) used gene-level
> expression data after filtering out samples considered as outliers, followed by the standardization of
> gene expression for each microarray experiment batch separately."
> — Method details / Sub-challenge 1 top two algorithms

The eleven batches each contain both training and test arrays, so that standardisation also took its
location and scale from the held-out arrays.

The paper's own description of the gene ranking is explicit that it was training-only — "those genes
having higher dot products with singular vectors that correspond to large singular values **across the
training samples**" — so that step is handled correctly and is kept correct in every condition here.
The triage row also recorded principal-component meta-genes; the paper's text goes straight from the
~6000 ranked genes to the ridge regression, and `meta.yaml` has been corrected.

## Building the two RMA fits

`GSE149440_RAW.tar` holds 735 CEL files plus the five brainarray GPL28460 ENTREZG files. The probe_tab
gives **3,579,193 PM probes in 32,830 probe sets**, matching the deposited matrix's 32,830 rows exactly
(3 to 3474 probes a set, median 67). Two RMA fits are needed and only two, because the split is a single
fixed holdout: one over all 735 arrays and one over the 367 training arrays with the held-out arrays
placed against the training probe affinities (the out-of-sample extension frozen RMA uses).

`preprocessCore` 1.72.0 is installed but every one of its C routines aborts with
`return code from pthread_create() is 22` in this environment, whatever `R_THREADS` is set to — the known
broken-threading build. The background correction therefore uses `affy::bg.adjust`, which is affy's own
single-threaded implementation of the same convolution model, and the quantile normalisation and the
median polish are implemented in numpy (`rma.py`). The median polish is checked against R's `medpolish`
to 3.6e-15 on a random matrix.

**Agreement with the matrix the organisers deposited** (`deposited_matrix_agreement` in `results.json`):
after the same batch adjustment, the per-gene correlation across the 735 arrays has median **0.9814**
(10th percentile 0.9648, **100% of genes above 0.9**), the per-array correlation across the 32,830 genes
has median **0.9997**, and the median absolute difference is **0.032** on the log2 scale. The residual is
attributable to `affy::bg.adjust` against oligo's background correction and to this audit's simplified
`removeBatchEffect`.

## Reproduction

The participating team's code is on Synapse behind a login, so there is no A0 and the pipeline is
reimplemented from the paper's description: **fidelity F3**. Assumptions, all listed in `results.json`:

* ridge `alpha` at scikit-learn's default of 1.0 — the paper does not give it;
* the gene count fixed at 6000, the figure the paper reports (the paper says the count was chosen by
  cross-validation on the training set, which is a training-only choice and so is correct in every
  condition);
* the SVD gene score read as the squared length of the gene's projection onto the leading left singular
  vectors, Σ_k (d_k V[g,k])², over the components whose squared singular value is above the average;
* `removeBatchEffect` implemented as recentring each batch on the mean of the fitting rows;
* no outlier arrays are excluded, because no list of the ones team 1 dropped is published — this cannot
  favour either condition, since the same arrays are used in all of them;
* **the reading of team 1's per-batch standardisation**, which needs its own section.

### Which reading of "standardization … for each microarray experiment batch separately"

Two readings are possible when the matrix holds both halves, and they are worlds apart.
`sensitivity.py` reports all three, each with the leaky RMA and batch correction in front of it:

| reading | test r | test RMSE | **training** RMSE |
|---|---|---|---|
| `all` — all 735 arrays of a batch standardised together | 0.5904 | 15.644 | **0.035** |
| `split` — each half of each batch standardised on its own rows | **0.8133** | **4.902** | 1.984 |
| `train` — the training rows' per-batch location and scale applied to both halves | 0.7686 | 5.652 | 1.984 |
| *published* | *0.83* | *4.5* | — |

The `all` reading is pathological, and the mechanism is worth recording because it is instructive. The
batches are split very unevenly between the challenge's two halves:

| batch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| training | 33 | 38 | 32 | 49 | 7 | 37 | 48 | 28 | 25 | 38 | 32 |
| test | 40 | 29 | 39 | 31 | 67 | 35 | 34 | 37 | 50 | 6 | 0 |

Standardising a batch over all its arrays leaves the training rows of that batch carrying an offset
(their mean minus the batch mean) and the test rows carrying the complementary offset, scaled by the
train/test ratio and of the opposite sign. Those offsets are near-perfect batch indicators in a
6000-dimensional feature space: the ridge finds them, memorises the per-batch mean gestational age
(training RMSE **0.035 weeks**), and at test time applies the signature with the sign reversed. Test
predictions run from 8.4 to 83.0 weeks and are biased upward in every batch, by +8 to +48 weeks, the bias
tracking the train/test ratio — batch 10, ratio 6.3, is off by **+47.9 weeks**.

Team 1 cannot have done this: they published r = 0.83. And they could not have detected it either, since
the test labels were blinded and the pathology does not appear in cross-validation inside the training
set — a failure mode a blinded challenge is specifically good at hiding. The `split` reading, which
reproduces both of their published statistics (r 0.8133 against 0.83, RMSE 4.902 weeks against 4.5), is
therefore taken as condition A, and `all` is reported as the declared variants `A_joint` and `B_joint`.
This is a choice between readings of an ambiguous sentence, settled by which one reproduces the authors'
own numbers; it is not a tuned parameter, and both readings are reported.

On that reading the reproduction verdict is **reproduced** (|0.8133 − 0.83| = 1.7 pp ≤ 5 pp; the RMSE
agrees to 0.4 weeks). `split` is still a leak: the test arrays' own location and scale are used.

## Conditions

One fold — the challenge's own split — and one repeat; the pipeline is deterministic. Because the split
is a single fixed holdout, each unsupervised step is a choice of input matrix rather than a stage refit
per fold, and the only step fitted inside the training set is the SVD gene ranking.

| condition | rma | batch | zbatch | r | RMSE | MAE | R² | Spearman |
|---|---|---|---|---|---|---|---|---|
| A | all | all | split | **0.8133** | 4.902 | 3.871 | 0.634 | 0.818 |
| B | train | train | train | **0.7712** | 5.620 | 4.446 | 0.519 | 0.775 |
| C_rma | train | all | split | 0.8133 | 4.912 | 3.938 | 0.632 | 0.816 |
| C_batch | all | train | split | 0.8133 | 4.902 | 3.871 | 0.634 | 0.818 |
| C_zbatch | all | all | train | 0.7686 | 5.652 | 4.426 | 0.513 | 0.772 |
| K_rma | all | train | train | 0.7686 | 5.652 | 4.426 | 0.513 | 0.772 |
| K_batch | train | all | train | 0.7712 | 5.620 | 4.446 | 0.519 | 0.775 |
| K_zbatch | train | train | split | 0.8133 | 4.912 | 3.938 | 0.632 | 0.816 |
| D — ridge on all 32,830 genes, everything in the training set | train | train | train | 0.7361 | 5.536 | 4.412 | 0.533 | 0.737 |
| A_joint *(variant)* | all | all | joint | 0.5904 | 15.644 | 13.533 | −2.731 | 0.630 |
| B_joint *(variant)* | train | train | joint | 0.5916 | 15.640 | 13.496 | −2.729 | 0.635 |

**Δ (A − B) in the paper's own metric: +0.0421 Pearson r, 95% paired-bootstrap CI (+0.0181, +0.0635).**
RMSE: +0.718 weeks (+0.366, +1.054). R²: +0.115 (+0.058, +0.176). All three intervals exclude zero.
Interaction −0.0027.

## What each per-step condition contributed

* **The organisers' RMA over all 735 arrays contributes nothing.** `C_rma` — the only change being that
  the quantile reference and the probe affinities come from the 367 training arrays, with the test arrays
  extended against them — gives r = 0.8133, the same to four decimals as A, and an RMSE 0.01 weeks worse.
  `K_rma` sits exactly on `C_zbatch`. This is a clean negative result on the path the triage flagged and
  the one the paper documents most explicitly.
* **`removeBatchEffect` over all 735 arrays contributes exactly nothing.** `C_batch` is identical to A in
  every digit and `K_batch` is identical to B, because the per-batch standardisation that follows it
  removes the same location differences a second time.
* **The whole effect is team 1's per-batch standardisation.** `C_zbatch` — the only change being that the
  per-batch location and scale come from the training rows — gives 0.7686, which is 4.5 pp below A and
  marginally below B; `K_zbatch` recovers all of A (0.8133). The gene sets A and B select overlap almost
  completely (Jaccard 0.975), so the effect is in the values, not in which genes are used.

## Conclusion

**Attenuated** (plan §9). Δ = +4.2 pp is below the 5 pp threshold, but the second clause applies: against
the honest baseline D (r = 0.7361), condition A's margin is 7.7 pp and condition B's is 3.5 pp, so the
advantage of the published pipeline over a plain ridge on all genes is more than halved when the
standardisation is taken inside the training set. The interval excludes zero, and Δ also exceeds the 2 pp
"no change" threshold of §8 (under the 5 pp sensitivity threshold it would not).

In plain terms: the published r = 0.83 is reproducible, and about 4 points of it come from having the
held-out arrays' own distribution available when the expression values were standardised. The organisers'
RMA and batch correction across all 735 arrays — the step the paper describes and the triage flagged —
turn out to cost nothing at all; what costs something is the participant-side per-batch standardisation
that the paper mentions in a single clause. Had the challenge distributed a training-only normalisation
and asked participants to extend it, the winning model would have scored about 0.77 rather than 0.81.

## Compute

The build is the expensive part: 735 CEL files read with `affxparser` (6 workers, ~80 min), background
correction (4 workers, ~12 min), the quantile pass against both references in one pass (4 workers,
~6 min), and the median polish for each fitting set (4 workers, ~17 min each). About 2.5 hours end to end
on a machine at load ~150, with 10.5 GB of per-array background-corrected intensities and two 10.5 GB
quantile-normalised matrices as intermediates. The conditions themselves are ~70 s each.

One bug is worth recording because it was silent: an earlier version of `rma.R` kept all 735 arrays in one
file and seeked to each array's offset, and interleaving `seek()` with `writeBin()` on an R connection
opened `"r+b"` dropped the first write after every seek, leaving the first array of every chunk filled
with zeros — 48 of 735. It showed up as a per-gene correlation of 0.44 against the deposited matrix.
`rma.R` now writes one file per array and never seeks, and `build.sh` asserts that no background-corrected
array is all zero before going on.

## Paths

```
studies/N0119/prepare.py       the brainarray PM index, the sample table, the deposited matrix
studies/N0119/read_cel.R       CEL -> /data/rba4/processed/N0119/pm/<GSM>.f32
studies/N0119/rma.R            affy::bg.adjust -> /data/rba4/processed/N0119/bg/<GSM>.f32
studies/N0119/rma.py           quantile references, quantile normalisation, median polish, extension
studies/N0119/build.sh         the whole build, resumable, with the all-zero check
studies/N0119/pipeline.py      RemoveBatch, BatchZ, SvdRank
studies/N0119/run.py           A, B, C_*, K_*, D and the A_joint/B_joint variants
studies/N0119/sensitivity.py   the three readings of the per-batch standardisation
studies/N0119/results.json, studies/N0119/sensitivity.json
tests/test_N0119.py            contract of the three custom steps and of the leaky/corrected switch
results/reproduction/N0119_metrics.tsv
results/predictions/N0119.tsv.gz
/data/rba4/processed/N0119/expr_all.npy, expr_train.npy   the two gene-level matrices
```
