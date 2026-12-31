# N0203 — three stacked leaks, and which one the 100 % belongs to

## The claim

> "The mean training and test accuracy values achieved through 5-fold cross-validation using VWCE,
> CLDN15, and ADCYAP1R1 as selected features were 100%. This optimal result remained constant across
> the 20 iterations of the 5-fold cross-validation (carried out by varying the seed)."
> (3. Results and Discussion > 3.1.2)

Three learned steps are fitted on all 602 quality samples before any fold is drawn. The paper states
one of them itself; the released repository settles the other two.

## The three paths

**sva** — `Preprocessing_CERVIX_CORPUS_HEALTHY.Rmd` line 159:

```r
batchMatrix <- batchEffectRemoval(qualityMatrix, qualityLabels, method = "sva")
```

KnowSeq's `batchEffectRemoval(method = "sva")` builds `mod <- model.matrix(~labels)`, calls
`num.sv(..., method = "leek")` — **279** surrogate variables here — and then `sva()` and `fsva()` over
the whole matrix at once. Two things cross the split: the surrogate variables are estimated from every
sample's expression, and the design matrix carries every sample's own class label. Classified **L2 with
an L1 component**, evidence **E3** for the mechanism (the Methods say only "batch effect correction …
sva") and **E1** for the scope, since the released code is explicit. `Classification_CERVIX_CORPUS_HEALTHY.Rmd`
then splits `expressionMatrixCorrected` fold by fold and never refits the correction.

**genes** — the signature is hard-coded at line 679 of the classification Rmd:

```r
selecc <- c('VWCE', 'CLDN15', 'ADCYAP1R1')
```

and the paper says where it came from:

> "Among the top two MRMR-selected genes from the 5-fold cross-validation, only the VWCE and CLDN15
> combination is observed in more than one fold (see Table 6). In fold 1, this combination is followed
> by the ADCYAP1R1 gene, whereas in fold 4, it is followed by SERTM1. … Therefore, the genes VWCE,
> CLDN15, and ADCYAP1R1 were selected to compose a gene signature, with which the 5-fold
> cross-validation was repeated."

The genes are chosen by looking across the folds of the very cross-validation that is then rerun to
score them, on the same `cv.Index`. Classified **L1 and L6**, evidence **E1**.

**minmax** — the paper states this one in as many words:

> "The original source code of this function was modified to perform min-max normalization on the
> training and test sets jointly."

and the modified `knn_test` in the repository does `train_plus_test <- rbind(train, test)` and then
rescales each column to [-1, 1] by that combined column's own minimum and maximum. Classified **L2**,
evidence **E1**. `studies/N0203/pipeline.py:minmax` reproduces it, constant columns included.

## What reruns, and what does not

`studies/N0203/prepare.R` runs the authors' own preprocessing with their own packages: their sample
sheet, their `set.seed(3)` undersampling to 300 + 300 + 25, `countsToMatrix`, `calculateGeneExpressionValues`
(cqn), `RNAseqQA` and `batchEffectRemoval`. It reproduces the undersampled cohort exactly and the
quality cohort to within two samples — **296 + 285 + 21 = 602** against Table 1's 295 + 284 + 21 = 600;
`RNAseqQA`'s outlier rules depend on the KnowSeq release and 1.24.0 keeps two more.

What does not rerun is the gene annotation. `getGenesAnnotation` queries Ensembl BioMart live, and the
2026 release is not the 2023 one: the matrix here has 59,197 genes, and the differential-expression step
on all samples yields **33** DEGs where the paper reports 19. VWCE, CLDN15 and ADCYAP1R1 are all present
in the universe but none of them is a DEG here, so the paper's exact triple cannot be re-derived. That
is a fidelity limit on the gene *names*, not on the order of operations: the procedure itself is
reproduced, and condition **A_sig** runs it end to end, taking the top three MRMR genes from the
all-sample corrected matrix — here **ZMYM4, AC087235.2, DUSP5-DT**.

Fidelity **F3**: the authors' data and their own preprocessing code, with the annotation release and the
bestK search as assumptions (their `knn_trn(..., LOOCV=T)` picks k by leave-one-out on the training
fold; `pipeline.best_k` uses KnowSeq's other default, 10-fold by 3 repeats, over the same caret grid
5, 7, …, 23 and the same training rows only).

## Results

5 folds × 5 seeds = 25 folds, stratified, every condition on the same folds. The paper's metric is
accuracy on the held-out fold; `balanced_accuracy` is given too because the healthy class is 21 of 602.

| condition | sva | genes | min-max | accuracy | balanced acc. | F1 macro |
|---|---|---|---|---|---|---|
| **A** (paper's order, published triple) | all | published | joint | **0.9226** | 0.7932 | 0.8317 |
| **A_sig** (paper's order, procedure's own triple) | all | all-sample | joint | **0.9960** | 0.9973 | 0.9972 |
| **B** (everything in fold) | fold | fold | train | **0.5781** | 0.5435 | 0.5099 |
| C_sva | fold | published | joint | 0.4070 | 0.3198 | 0.3088 |
| C_genes | all | fold | joint | 0.9930 | 0.9952 | 0.9952 |
| C_minmax | all | published | train | 0.9219 | 0.7928 | 0.8289 |
| K_sva | all | fold | train | 0.9927 | 0.9920 | 0.9934 |
| K_genes | fold | published | train | 0.3980 | 0.3103 | 0.3030 |
| K_minmax | fold | fold | joint | 0.5767 | 0.5485 | 0.5135 |

**A − B = +0.3445 accuracy, paired bootstrap 95 % interval [0.2907, 0.4053]** (balanced accuracy
+0.2497 [0.1366, 0.3638]; F1 macro +0.3218 [0.2237, 0.4233]). Far outside the plan's 2 pp no-change
band, in both directions of the sensitivity range.

Per step, against A:

* **A − C_sva = +0.5156 [0.4618, 0.5664]**. Refitting the surrogate variables inside the fold is the
  whole effect and more: the published triple then classifies at 0.407, below the 0.49 majority class.
* **A − C_genes = −0.0704 [−0.0980, −0.0449]**. Correcting the signature choice *raises* accuracy,
  because on this annotation the published triple is not the best triple; with per-fold MRMR on the
  leaky matrix the classifier reaches 0.993.
* **A − C_minmax = +0.0007 [−0.0066, +0.0083]**. The one leak the paper states verbatim contributes
  nothing measurable. The three genes are so far apart between classes on the corrected matrix that
  whose minimum and maximum set the scale makes no difference.

Interaction, (A − B) − Σ(A − C_i) = 0.3445 − 0.4459 = **−0.1013**: strongly sub-additive, which the K
conditions explain. K_sva — the all-sample correction leaking and nothing else — already gives 0.9927,
so the other two paths have nothing left to add. K_genes (0.3980) and K_minmax (0.5767) each sit at or
below B. **The 100 % is the sva path, essentially alone.**

## Why the signature looked stable

Over the 25 folds the top-three MRMR genes taken from the all-sample corrected matrix form 15 distinct
triples, but **ZMYM4 appears in 22 of 25 and AC087235.2 in 20 of 25** — a stable pair followed by a
varying third gene, which is exactly the pattern Table 6 reports for VWCE and CLDN15. Taken from the
in-fold corrected matrix the same procedure gives **24 distinct triples in 25 folds**, no gene appearing
in more than 11. The apparent reproducibility that justified fixing a signature is produced by the
correction, not by the genes.

The paper's own intermediate figure supports the decomposition from the other side: before the signature
was fixed, with MRMR run per fold, it reports test F1 97.26 % and precision 99.5 %. That is condition
C_genes, and C_genes here gives F1 macro 0.9952 — the per-fold MRMR run is only slightly worse than the
fixed signature as long as the all-sample correction stays in place.

## Reproduction verdict

A gives 0.9226 against the published 1.00, a shortfall of **7.7 pp: partial** by plan §7. A_sig gives
0.9960, **0.4 pp: reproduced**. The literal triple does not reach 100 % on a 2026 annotation; the
procedure that produced it does. Both are reported, and neither was tuned toward the published value —
A_sig was defined before it was run, as the paper's own procedure applied to this gene universe, and its
genes come from `prepare.py`'s all-sample DEG and MRMR step.

## Conclusion verdict

**Attenuated**, by the letter of plan §9 applied from the top.

* *Not assessable* — no, the claim is recomputable.
* *Inconclusive* — no. A against the published value is `partial`, not `not_reproduced`, and the
  A − B interval is 11.5 pp wide and excludes zero.
* *Reversed* — the test is whether A's 95 % lower bound is above chance while B's interval contains
  chance. Bootstrapping each condition on its own (`studies/N0203/chance.py`, 2000 sample-level draws
  per repetition over the out-of-fold predictions) gives A at 0.9226 **[0.8970, 0.9468]** and B at
  0.5778 **[0.5216, 0.6296]** for accuracy, against a majority-class rate of 0.4917 (stratified-random
  0.4671). A is far above chance, but B's interval does not reach down to chance either, and the same
  holds for balanced accuracy: A 0.7936 [0.7127, 0.8789], B 0.5435 [0.4487, 0.6292], chance 1/3. So the
  Reversed test does not fire.
* *Attenuated* — Delta is 34.45 pp, far above the 5 pp threshold. **This is the verdict.**

The claimed result is nevertheless gone: a seed-invariant 100 % becomes 0.578 accuracy and 0.544
balanced accuracy, and the published three genes on an in-fold-corrected matrix (C_sva, 0.4073
[0.3555, 0.4635]) are *worse* than always guessing the majority class. The plan's Reversed test asks
only whether the corrected arm still beats chance, and a three-gene kNN that is right 58 % of the time
on a 49 %-majority problem does. "Attenuated" is what the rule returns; it should not be read as
"mostly survived".

## Not done, and why

* **COMPUTE / repetitions.** 5 repetitions, not the plan's 20 and not the paper's 20. Each fold needs
  its own `sva(n.sv = 279)` and `fsva()` over 59,197 genes by 602 samples, about 150-220 s, plus two
  `DEGsExtraction` + MRMR passes; 25 folds took 48 min across 4 R processes on a machine at load 100-250.
  The accuracy spread across seeds is small compared with every difference reported above.
* **METHOD_UNDERSPECIFIED / no A0.** The authors' folds come from `createFolds(qualityLabels, 5,
  returnTrain = T)` under `set.seed(22)` in R; the condition grid is in Python on `StratifiedKFold`.
  A is their order of operations on their preprocessing, but not their fold indices, so no separate A0
  is claimed.
* The second task of the paper (ICA1L, adenocarcinoma versus squamous) is not audited; the brief is
  the three-class task that carries the 100 % claim.
* No baseline D is run. There are no covariates in this analysis to build one from, and the two
  reference levels the plan's conclusion rule needs - the majority-class rate 0.4917 and the
  stratified-random rate 0.4671 - are computed in `studies/N0203/chance.py` instead.
* cqn's subset quantile normalisation across samples and the global minimum shift, and `RNAseqQA`'s
  outlier removal over all samples, are further cross-sample steps upstream of everything here. They
  are held identical in every condition and recorded in `meta.yaml:noted_not_audited` rather than
  separated.

## Paths

`studies/N0203/prepare.R`, `studies/N0203/folds.R`, `studies/N0203/prepare.py`,
`studies/N0203/pipeline.py`, `studies/N0203/run.py`, `studies/N0203/results.json`,
`studies/N0203/chance.py`, `studies/N0203/chance.json`, `tests/test_N0203.py`,
`results/reproduction/N0203_metrics.tsv`,
`results/predictions/N0203.tsv.gz`, and the intermediates under `/data/rba4/processed/N0203/`.
