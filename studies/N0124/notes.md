# N0124 — a PCA on every spectrum, and 100 % that was never 100 %

## The claim

> "This protocol has achieved 100% accuracies for fungal identification at the species level."
> (Abstract)

> "With a minimum of 5 spectra and a maximum of 15 spectra per patients’ isolates, we achieved perfect
> identification of all 7 species with 100% accuracies (Figure 4B). In all 10 resampling profiles, the
> cell-level accuracies averaged from 7-species classification fluctuate around 91.0%, and the
> patient-level accuracies achieved 100% in all cases (Figure 1C)."
> (Results > Accurate identification of fungi at 100% accuracy for 94 fungal strains)

115,129 single-cell Raman spectra from 94 clinical isolates, one isolate per patient, 7 species. The
audited sentence is one line of the Methods:

> "Prior to model training, all Raman spectra underwent pre-processing that included scaling, centering,
> and dimension reduction using principal component analysis (PCA) to the first 100 principal components."
> (Materials and methods > Classification models)

*All* Raman spectra: the per-channel mean and standard deviation and the 100-component basis are computed
over the whole database, and only then are the folds drawn. The folds themselves are drawn at patient level
and are drawn correctly — the authors are careful about the thing most papers get wrong here:

> "Ten-fold cross validation was used during model training. For each fold, 14 patient’ isolates were
> assigned to the test set with 2 patients per each species, and the remaining 80 patients were assigned
> to the train set."

So no spectrum of a held-out isolate is ever in the training set. What crosses the split is only the
contribution of those spectra to the scaling constants and to the basis. Both steps are unsupervised — no
label crosses — so by plan §13 this is a departure from the conditions of inductive evaluation, not label
leakage. Classified **L2** (the scaling) and **L3** (the representation), evidence **E1**: the Methods
state it directly, and Supplementary Note 1's pseudocode puts no refitting inside the fold loop.

## Two more paths, named but not measured

Both are **L6**, and both are visible in the paper's own text.

*The algorithm.* Four algorithms were compared on the single-cell classification of the same database that
is then reported (Supplementary Table S2: LDA 91.20 %, SVM 91.10 %, kNN 82.60 %, LR 84.40 %), and

> "Due to the high performance of the LDA algorithm in distinguishing different species, with additional
> merits such as low computational cost and simplicity of a linear model, LDA was employed in building a
> classification model."

The margin over SVM is 0.1 pp with overlapping stated intervals, and the paper gives runtime as the
deciding reason ("LDA, compared to SVM, has a lower computation cost therefore only required around a
quarter of the computational time"), so the selection pressure is weak — but the comparison was made on the
reported evaluation. `run.py --algos` implements the four as side conditions; it was not run (COMPUTE).

*The sizes.* Two design constants of the reported evaluation were read off accuracy curves computed on the
same task:

> "It was found that when train size reached 200 SCRS per isolate, a maximum train and test accuracy and a
> minimum train error were achieved (Figure 3A)."

and "Interestingly, we found that as low as 5 SCRS per sample were sufficient to evaluate the performance of
the trained model (Figure 3B)". The 200 training spectra per isolate and the 5-spectrum decision block are
therefore both chosen on test accuracy. Not measured (COMPUTE); taken as stated in every condition.

## What the published statistics actually are

This matters more than it looks. Supplementary Note 1 defines both headline numbers, and neither is the
accuracy over the held-out spectra:

> "For single-cell accuracies calculation: single-cell accuracy=# of correctly predicted spectra for 94
> patients **/** 94×5. For patient-level accuracies calculation: if max(freq) ≥ 3 for 5 predictions: compute
> the final diagnosis via majority vote; if max(freq) ≤ 2 for 5 predictions: resample another 5 spectra and
> predict again until max(freq) ≥ 3; compute the final diagnosis via majority vote. patient-level accuracy=#
> of correctly predicted patient **/** 94"
> (Data_Sheet_1.docx, Supplementary Note. The two `/` in bold are the fraction bars of the original
> equations, which the .docx flattens to "…for 94 patients94×5" and "…predicted patient94"; the line breaks
> between the pseudocode steps are the original's, run together here.)

Both denominators are 94 patients with 5 predictions each — 470 spectra per resampling, not the 7,000
held-out spectra a fold-pooled accuracy would use. `studies/N0124/paper_metric.py` recomputes them with the
authors' denominators from the saved out-of-fold predictions, and that is the primary table below.

## What reproduces

`prepare.py` parses the deposited CSV to 115,129 × 960 over 94 strains and 7 species, with 14 *C. albicans*,
14 *C. tropicalis*, 14 *C. krusei*, 13 *C. glabrata*, 13 *C. guilliermondii*, 13 *C. parapsilosis* and
13 *C. neoformans* — exactly Supplementary Table S3's counts, so the fold arithmetic closes: 14 held out at
2 per species leaves 80 training isolates. Row sums cluster tightly at 61.88 (range 56.1–80.9), confirming the deposit is the
post-normalisation matrix — the input that goes *into* the audited step — rather than raw intensities.

The per-species structure reproduces well. Figure 4A's seven recalls against condition A:

| species | Figure 4A | condition A | condition B |
|---|---|---|---|
| *C. albicans* | 0.81 | 0.830 | 0.827 |
| *C. glabrata* | 0.86 | 0.894 | 0.878 |
| *C. guilliermondii* | 0.83 | 0.825 | 0.815 |
| *C. tropicalis* | 0.79 | 0.792 | 0.787 |
| *C. krusei* | 0.96 | 0.942 | 0.936 |
| *C. parapsilosis* | 0.98 | 0.906 | 0.907 |
| *C. neoformans* | 0.98 | 0.997 | 0.997 |
| **mean** | **0.8871** | **0.8838** | 0.8782 |

The ordering is reproduced and the mean agrees to 0.33 pp. Note what that implies: **the paper's own
confusion matrix averages to 88.71 %, not the 91.0 % the sentence next to it quotes.** The rebuild matches
the figure; it is the number in the text that is 2.6 pp high. (Supplementary Table S2 has its own arithmetic
problem: LDA 91.20 % with a stated confidence interval of (0.9043, 0.9191), which excludes its own point
estimate.)

## Results

20 repetitions × 10 folds = 200 folds, patient-level, every condition on identical fold indices and
identical 200/50 spectrum samples. Because each fold's test set is exactly 100 spectra per species, pooled
accuracy and fold-mean accuracy agree to four decimals, as do accuracy and balanced accuracy.

Both statistics are in `results/reproduction/N0124_metrics.tsv` alongside the spectrum-level ones, one
row per condition per repetition, so the aggregation of plan §10 reads the paper's own headline rather
than a pooled accuracy the paper never reported.

**The paper's own statistics** (94 isolates × 5 predictions, Supplementary Note 1):

| condition | scale | pca | patient-level acc. | single-cell acc. |
|---|---|---|---|---|
| **A** (paper's order) | all | all | **0.9495** | **0.8795** |
| **B** (both in fold) | fold | fold | **0.9420** | **0.8726** |
| C_scale ≡ K_pca | fold | all | 0.9495 | 0.8786 |
| C_pca ≡ K_scale | all | fold | 0.9436 | 0.8731 |

**A − B = +0.0074 patient-level, paired bootstrap 95 % interval [−0.0213, +0.0532]**; single-cell
+0.0069 [−0.0128, +0.0298]. Both inside the plan's 2 pp no-change band and inside its strictest 1 pp
sensitivity threshold, both intervals containing zero.

Pooled over all 7,000 held-out spectra per repetition the same contrast is sharper, because the sample size
is fifteen times larger: accuracy A 0.8838 against B 0.8782, **+0.0056 [+0.0001, +0.0104]**, and AUROC
+0.0011 [+0.0006, +0.0016]. So the leak *is* worth something — about half a percentage point of single-cell
accuracy, just detectable — and is worth nothing the paper would have noticed.

Per step, against B:

* **C_scale − B = +0.0049 [+0.0001, +0.0101]** (single-cell, pooled). Leaving only the PCA leaking recovers
  almost the whole of A − B.
* **C_pca − B = +0.0006 [−0.0019, +0.0031]**. Leaving only the scaling leaking recovers nothing.

Equivalently, against A: removing the scaling leak costs 0.08 pp, removing the PCA leak costs 0.51 pp, and
at the patient level C_scale equals A to every digit (both 0.9495) while C_pca drops to 0.9436.
**The effect, such as it is, is entirely the principal components; the channel scaling contributes nothing
measurable.** The interaction (A − B) − Σ(A − C_i) is −0.0003 at the single-cell level and +0.0015 at the
patient level: additive, as two tiny independent effects should be.

## Why the leak is free here

Not luck, and not because the basis is unchanged. The per-fold 100-component subspace is genuinely
different from the all-spectra one: the mean canonical correlation between them is **0.9415**
(0.9299–0.9481, averaged over 30 fold-level comparisons — the 10 folds of each of the first 3
repetitions, each per-fold basis compared against the single all-spectra basis) and the largest
principal angle averages **83.4°** — the trailing directions
of a 100-component basis are noise and point almost anywhere. The classifier does not care, because the
species information lives in the leading components, which 80 isolates determine about as well as 94 do.
Dropping 14 of 94 isolates from an unsupervised fit over 115,129 spectra simply does not move the part of
the basis that carries signal.

The patient-level vote then absorbs what little is left. The majority vote needs only 3 of 5 spectra to
agree: at 88 % single-cell accuracy with errors spread over six wrong classes, 98.0 % of isolates are
decided on the first five spectra, the mean is 5.09 spectra, and **no isolate is ever unresolved at 15** —
which independently confirms the paper’s "a maximum of 15 spectra per patients’ isolates". Raising the
ceiling from 15 to 50 changes nothing to any digit.

## Reproduction verdict

**reproduced**, with the margin worth stating.

A0 — condition A at the paper's own 10 resamplings — gives patient-level **0.9564** against the published
1.00, a shortfall of **4.4 pp**, inside the 5 pp band of plan §7. At the 20 repetitions plan §6 requires the
figure is 0.9495, 5.05 pp short, which the first clause would call *partial*; the second clause also applies,
since 1.00 lies inside A0's 95 % sample-level interval [0.8830, 1.0000]. Single-cell A0 is 0.8815 against
the 0.910 in the text (2.9 pp) and against Figure 4A's implied 0.8871 (0.6 pp).

But the claim is not a mean. It is "the patient-level accuracies achieved 100% in all cases", and that does
not reproduce: over 20 repetitions condition A ranges from **0.9149 to 0.9894** — 8 isolates of 94
misidentified at worst, 1 at best — and **not one repetition of twenty reaches 100 %**. B ranges 0.9043 to
0.9787. The level is reproduced to within the plan's band; the invariance is not, and the gap is not the
leak's doing, since the corrected arm misses 100 % by about as much as the uncorrected one.

## Conclusion verdict

**Maintained**, by plan §9 from the top.

* *Not assessable* — no, the claim is recomputable from the deposited spectra.
* *Inconclusive* — no. A0 is `reproduced`, and the patient-level Δ interval is 7.5 pp wide, far under the
  20 pp clause.
* *Reversed* — no. A's 95 % lower bound is 0.8830 and B's is 0.8723, both far above the 0.1489
  majority-isolate rate and the 1/7 uniform rate, so B's interval nowhere near reaches chance.
* *Attenuated* — no. Δ is 0.74 pp at the patient level and 0.69 pp at the single-cell level, an order of
  magnitude below the 5 pp threshold.

Here "Maintained" means what it says, unlike some entries in this audit: both deltas sit inside the 2 pp
no-change band and inside the 1 pp sensitivity threshold, and the one interval that excludes zero
(+0.0001 to +0.0104 on pooled single-cell accuracy) excludes it by a hair and bounds the whole effect at
about one percentage point. A paper that fits an unsupervised 100-component PCA on every spectrum, and then
splits at patient level, has made a real methodological error that costs it almost nothing.

Two things this verdict does not cover. The two L6 paths are named and quoted but unmeasured, and the
reported 100 % is not reproduced by *either* arm — a separate finding from the leak, and the more
consequential one for a reader deciding whether to trust the protocol.

## Not done, and why

* **COMPUTE — the L6 algorithm choice.** The honest counterfactual for "LDA was employed in building a
  classification model" is an inner cross-validation over LDA, SVM, kNN and LR inside each outer training
  fold. One `SVC` fit on 16,000 × 100 takes about 20 s, so a 3-fold inner search would add roughly 2,400
  fits. `run.py --algos` implements the four algorithms as side conditions but was not run.
* **COMPUTE — the L6 training size.** Measuring the optimism of the 200-spectra training size read off
  Figure 3A needs the whole condition grid repeated over a sweep of training sizes.
* **METHOD_UNDERSPECIFIED — fold indices.** No seed is given for the draw of 14 isolates per fold or for the
  200/50 spectrum sampling, so A runs the authors' order of operations on this study's own fold indices. A,
  B and every C and K condition share those indices exactly, so the contrast is unaffected; only the
  comparison with the published value carries the assumption.
* **The bacteria-versus-fungi task is skipped.** It is the first performance figure in the abstract (100 %
  sensitivity and specificity, ROC-AUC 1), but its 350 fungal and 300 bacterial spectra are deposited
  nowhere — the figshare item contains no bacterial spectra — so by plan §5.2 the representative task moves
  to the species-level identification that carries the 100 % claim.
* **The urine samples are not audited.** Seven uncultured UTI samples (Table 1) are a demonstration on
  7 cases with no deposited spectra.
* **Upstream per-spectrum steps are fixed.** Quality control, cosmic-ray correction, polyline baseline
  subtraction, area normalisation and interpolation onto the common axis are already applied in the deposit
  and cannot be varied; they act one spectrum at a time and are not leaks.
* **Instrument confounding is recorded, not separated.** 47 of the 94 strains were measured on both
  spectrometers (HORIBA 66,217 spectra, WITEC 48,912). Instrument is never a feature and folds are drawn on
  isolates, so every condition carries this identically.
* **A data discrepancy worth recording.** The Methods say "more than 1,000 single cells were measured for
  each fungal clinical isolate", but 9 of the 94 deposited strains have fewer (minimum 776, *C. krusei*
  B270). The fold design needs only 200 training or 50 test spectra, so nothing here depends on it.

## Paths

`studies/N0124/prepare.py`, `studies/N0124/pipeline.py`, `studies/N0124/run.py`,
`studies/N0124/paper_metric.py`, `studies/N0124/results.json`, `studies/N0124/paper_metric.json`,
`studies/N0124/meta.yaml`, `tests/test_N0124.py`, `results/reproduction/N0124_metrics.tsv`,
`results/predictions/N0124.tsv.gz`, `results/predictions/N0124_patient_level.tsv.gz`,
`results/predictions/N0124_paper_metric_cap15.tsv.gz`, and the parsed matrix and prepare check under
`/data/rba4/processed/N0124/`.
