# N0266 — a reproduced 0.9339, and the step it actually belongs to

## The claim

> "We select the result with the highest accuracy in cross-validation as the optimal feature
> diagnosis gene combination under this algorithm. As shown in Figure 7(a), the number of
> factors with the highest accuracy is 19, and the accuracy is 0.9339."
> (3. Results > 3.5)

Two sentences, two leaks. The subset size is chosen as the maximum of a cross-validation curve,
and that maximum is then reported as the model's accuracy. Everything upstream of it — the batch
correction, the differential expression, the three screening algorithms — ran on the same 76
samples the curve is computed on:

> "Taking the combined dataset samples as the training set, three different optimization
> algorithms are used for gene feature screening: LASSO (least absolute shrinkage and selection
> operator), RFE (recursive feature extraction), and RF (random forest)." (2. Methods > 2.6)

## The cohort rebuilds exactly

`prepare.py` reconstructs the merged set from the three deposited count tables and lands on the
paper's Table 1 to the sample: GSE151631 7 normal / 19 KC, GSE77938 25 / 25, merged **32 Ctrl +
44 KC = 76**, with GSE112155 (10 / 10) held back. The paper's own section 3.1 says "the KC (44
samples) vs. Ctrl (32 samples) groups in the combined dataset", which agrees.

The series matrices that triage could reach carry sample metadata only; the expression had to come
from the supplementary count tables, and GSE151631's columns are site codes (`DN*`, `LE*`, `KC*`,
`KJ*`) rather than the series matrix's "Control n" / "Keratoconus patient n". Reading `DN*`+`LE*`
as the 7 controls and `KC*`+`KJ*` as the 19 patients is an inference, and it checks out three ways:
4+3 = 7 and 7+12 = 19 reproduce Table 1, and they reproduce the series summary's "7 African
American, 12 Middle Eastern subjects, and 7 controls".

24,072 gene symbols are shared by the two merged series and 15,583 survive a label-free
low-expression filter. On all 76 samples the differential-expression step keeps **894** genes
against the paper's 1246 — the Methods name limma and the Results name edgeR for the same step, so
some gap was expected — and intersecting those with the eleven KEGG pathways of the paper's own
Table 3 leaves **204**, against the 146 the paper's longer chain arrives at.

## What was not rebuilt

Sections 2.3–2.5 — ssGSEA over 28 immune cell types, the between-group *t*-test that retains 18 of
them, the Pearson filter to 1046 genes, WGCNA at power 22, and the DAVID/GSVA KEGG cross-talk
network — are **not** reproduced. WGCNA, GSVA and `lars` are not installed here, DAVID is a web
tool that cannot be scripted faithfully, the immune gene-set definitions are never named, and
section 2.4's stated universe ("the expression levels of all genes in the combined samples")
contradicts Table 2, whose module sizes sum to 5453 — so WGCNA's input was pre-filtered by a rule
the paper does not give. Those three steps are collapsed into one fixed, label-free restriction to
the Table 3 pathway genes, applied identically in every condition (`METHOD_UNDERSPECIFIED`, scoped
to them). This stands in for the narrowing; it does not reproduce it. It does not exclude the
paper's answer: **all eight published signature genes survive into the pool.** The audited contrast
therefore covers the batch correction, the DEG filter, the three screening algorithms, the column
standardisation and the subset-size choice — which is where the leaks are — and not those three.

## Reproduction

A0 reruns the published quantity under the authors' order: ComBat and the DEG filter on all 76,
the genes ranked on all 76, and the accuracy of the subset read off a cross-validation curve.

| subset size | 2 | 6 | 10 | 15 | **19** | 25 | 30 | 50 | 80 |
|---|---|---|---|---|---|---|---|---|---|
| LOOCV accuracy | .9342 | .8553 | .9342 | .9342 | **.9342** | .9342 | .9079 | .9211 | .9605 |

At the published subset size of 19 the accuracy is **0.93421 against the published 0.9339, a
difference of 0.03 pp** — `reproduced` by plan §7, and about as close as this kind of
reimplementation gets. Ten-fold instead of leave-one-out gives the same value at k = 19. The
paper's "cross: 100 fold cross-validation" is not defined at n = 76, where leave-one-out is the
finest partition, so both are reported.

Two things the curve says that the paper does not. Its maximum over the sizes tried is not at 19
but at **80 (0.9605)**; and the curve is flat at 0.9342 across sizes 10–25 and again at 40. "The
number of factors with the highest accuracy is 19" picks one point off a plateau.

Fidelity **F3**: the authors' own deposited data and cohort, reimplemented from the text (no code
was released), with limma, a single common subset size for the three algorithms, e1071's named
defaults, and the collapsed narrowing as recorded assumptions.

## Results

Stratified 5-fold, 3 repetitions, every condition on the same folds, same model, same grid
(`screen__k` ∈ {15, 19, 30, 50}), same inner-search budget (3-fold). Accuracy is the paper's metric.

| condition | combat | deg | screen | scale | size | accuracy | balanced | AUROC | MCC |
|---|---|---|---|---|---|---|---|---|---|
| **A** (paper's order) | all | all | all | all | on reporting CV | **0.9298** | 0.9223 | 0.9827 | 0.8569 |
| **B** (everything in fold) | fold | fold | fold | train | inner CV | **0.8991** | 0.8916 | 0.9508 | 0.7929 |
| C_combat | fold | all | all | all | reporting | 0.9386 | 0.9313 | 0.9768 | 0.8758 |
| C_deg | all | fold | all | all | reporting | 0.9254 | 0.9171 | 0.9607 | 0.8483 |
| C_screen | all | all | fold | all | reporting | 0.8991 | 0.8944 | 0.9467 | 0.7926 |
| C_scale | all | all | all | train | reporting | 0.9342 | 0.9276 | 0.9830 | 0.8655 |
| C_tuning | all | all | all | all | inner CV | 0.8947 | 0.8835 | 0.9586 | 0.7854 |
| K_combat | all | fold | fold | train | inner | 0.8860 | 0.8774 | 0.9399 | 0.7654 |
| K_deg | fold | all | fold | train | inner | 0.8904 | 0.8797 | 0.9382 | 0.7756 |
| K_screen | fold | fold | all | train | inner | 0.9386 | 0.9313 | 0.9714 | 0.8750 |
| K_scale | fold | fold | fold | all | inner | 0.8991 | 0.8916 | 0.9508 | 0.7929 |
| K_tuning | fold | fold | fold | train | reporting | 0.9167 | 0.9096 | 0.9560 | 0.8294 |

**A − B = +0.0307 accuracy, paired bootstrap 95 % interval [−0.0658, +0.1184]** (balanced accuracy
+0.0308 [−0.0732, +0.1352]; AUROC +0.0320 [−0.0083, +0.1064]; MCC +0.0640 [−0.1378, +0.2620]).

Per step, against A:

* **A − C_tuning = +0.0351 [0.0000, +0.0921]**. Choosing the subset size by an inner cross-validation
  instead of off the reported curve costs more than the whole A − B gap, and it is the only step
  whose interval does not reach below zero.
* **A − C_screen = +0.0307 [−0.0395, +0.1053]**. Refitting LASSO/RFE/RF inside the fold costs
  exactly the A − B gap.
* **A − C_combat = −0.0088 [−0.0526, +0.0263]**, **A − C_deg = +0.0044 [−0.0526, +0.0526]**,
  **A − C_scale = −0.0044 [−0.0263, 0.0000]**. Nothing, and the batch correction is faintly
  negative: moving sva inside the fold *raises* accuracy here.

The K conditions say the same from the other side. **K_screen alone reaches 0.9386 — above A
itself** — and K_tuning reaches 0.9167, while K_combat (0.8860) and K_deg (0.8904) sit at or below
B, and **K_scale equals B to four decimals (0.8991)**: a per-column affine map fitted on 76 rows
instead of 61 moves nothing whatever. Interaction (A − B) − Σ(A − C_i) = 0.0307 − 0.0570 =
**−0.0263**, sub-additive, as it must be when two steps each already account for the whole gap.

**The 0.9339 belongs to the subset-size choice and the screening, not to the batch correction.**
That is the inversion worth recording: section 2.2's sva step is the one the paper describes most
carefully and the one a reader would flag, and it is worth nothing. The step that carries the
number is the sentence in section 3.5 that reports a maximum as a measurement.

The same contrast, measured directly on the published quantity rather than through the condition
grid: on all 76 samples the reporting-CV accuracy at k = 19 is **0.9342**, and the same pipeline
with the subset size chosen by an inner cross-validation gives **0.8947** — a 3.95 pp drop
(`external.json`).

## Why the "optimal" gene count is not a quantity

Under condition A the reporting cross-validation picks **k = 15 in every fold of every
repetition**. Under B the inner cross-validation picks **all four of 15, 19, 30 and 50** across
folds. The number the paper reports as "the number of factors with the highest accuracy" is not
stable enough to be read as a property of the data.

The genes are no steadier. At the published k = 19 the three algorithms' overlap on all 76 samples
is **2 genes (MAP3K8, VWF)** against the paper's 8 from sets of 15, 19 and 18 — the three
"independent" algorithms agree far less here than they did there. Inside the folds the overlap is
2–3 genes, **4 distinct sets in 5 folds**, mean Jaccard against the all-sample selection **0.433**
(0.25–1.00). Under A the per-fold Jaccard is 1.00 by construction, which is the self-check that the
condition is doing what it says.

## The external series

Section 2.7 says "Finally, in the validation dataset GSE112155, the effectiveness of the diagnostic
model is verified." The paper reports no accuracy there, only that the eight genes' group
differences agree in direction for five of them. Trained on all 76 merged samples and tested on
GSE112155's 20, with each gene standardised within each cohort (GSE112155 is a third platform and
its batch is absent from the merged set, so ComBat cannot map it):

| signature | accuracy | balanced | MCC | AUROC |
|---|---|---|---|---|
| the paper's own eight genes | 0.40 | 0.40 | −0.218 | 0.450 |
| this rebuild's two genes | 0.50 | 0.50 | 0.000 | 0.470 |

GSE112155 is **10 control and 10 keratoconus, 20 samples**, so the classes are exactly balanced and
the majority-class rate and the balanced-chance rate coincide at **0.50**; "at or below chance"
means both at once, with no distinction to draw. The published eight land at 0.40 accuracy with an
MCC of −0.218 and an AUROC of 0.450 — below chance on every one of the four, i.e. ranking the 20
samples slightly the wrong way round. The two-gene rebuild lands exactly at chance (0.50, MCC 0.000).

This does not contradict a claim the paper made — it never claimed an accuracy there — and the cross-cohort normalisation is my choice, recorded as
an assumption. But the series the paper calls its validation set does not support a diagnostic
model, and nothing in the paper's own use of it would have revealed that.

## The labelled-design reading

The paper names sva and its version and never writes `model.matrix`, `mod`, `covariate`, `design
matrix` or `ComBat` — all six terms occur zero times in the full text. Whether the design matrix
carried the KC/Ctrl label is therefore unknown (**E3**), and it is a distinct mechanism: a labelled
design lets a held-out sample's own class label enter its own corrected values, not merely the
other samples'. Both readings were run. With the label in the design (2 repetitions): A 0.9474,
B 0.9211, **A − B = +0.0263 [−0.0132, +0.0789]** — the same small, zero-straddling gap, and the same
ordering of steps, with K_screen and K_tuning again carrying it. The labelled design raises both
arms by about 2 pp and changes no conclusion.

## Reproduction verdict

**reproduced.** 0.93421 against 0.9339 at the published subset size, a difference of 0.03 pp, far
inside plan §7's 5 pp band. Nothing was tuned toward it: the subset-size grid, the thresholds and
the model defaults were all fixed from the text before the curve was computed, and the curve's own
maximum sits elsewhere (k = 80).

## Conclusion verdict

**Maintained**, by plan §9 applied from the top.

* *Not assessable* — no; the claim recomputes.
* *Inconclusive* — no. A0 is `reproduced`, and the A − B interval is 18.4 pp wide, under the 20 pp
  threshold, so the clause does not fire even though the interval contains zero.

  **This is the load-bearing consequence of the COMPUTE limit, and it should be read next to the
  verdict rather than at the end.** The interval is 18.4 pp wide because the estimate rests on
  3 repetitions of stratified 5-fold on 76 samples instead of the plan's 20 repetitions — the
  machine killed any process longer than a few minutes (see *Not done*). The Inconclusive clause
  needs the width to exceed 20 pp *and* the interval to contain zero; it has the second and misses
  the first by 1.6 pp. More repetitions would narrow the interval and so push it further from
  Inconclusive rather than toward it, but they could also move the point estimate, and at 3
  repetitions neither the width nor the sign of Delta is settled. "Maintained" here therefore
  rests on a precision this run does not have much of, and the distance from Inconclusive is one
  repetition's worth of noise.
* *Reversed* — no. This is an accuracy-level claim, not a ranking one, and both arms sit far above
  the 0.5789 majority-class rate (A 0.9298, B 0.8991).
* *Attenuated* — Delta is 3.07 pp, below the 5 pp threshold. Does not fire.
* *Maintained* — this is the verdict.

It should be read narrowly. Delta is above the 2 pp no-change band of §8 (inside it at the 5 pp
sensitivity, outside at 1 pp), its interval covers zero, and the honest arm still classifies
keratoconus at 0.90 accuracy. What does not survive is the *specificity* of the published claim:
the "optimal" count of 19 is one point on a plateau that the inner cross-validation never
reproduces, the eight genes shrink to two, and the signature is at chance on the paper's own
validation series. The accuracy is real; the gene list and the count are not findings.

## Not done, and why

* **COMPUTE / repetitions and folds.** 3 repetitions of stratified 5-fold (2 for the labelled-design
  arm), not the plan's 20, and 5 outer folds rather than 10. The machine was shared with the other
  studies of this audit at a load average near 45 on 32 cores, and processes longer than a few
  minutes were repeatedly killed; the grid was finished as 60 separately checkpointed
  (condition, repetition) units of 9–42 s each, and the paired bootstraps were memoised the same
  way (`/data/rba4/processed/N0266/ckpt/`). The bootstrap draw counts are 1000 for A versus B and
  300 for the C and K intervals, recorded in the file names. This is the main reason the A − B
  interval is as wide as it is.
* **METHOD_UNDERSPECIFIED / sections 2.3–2.5**, scoped and described above.
* The paper's own 100-fold cross-validation cannot be run at n = 76, so no condition uses it; A0
  reports leave-one-out and 10-fold instead.
* The abstract also names random forest and a generalised linear model. Only the SVM is audited —
  it is the model sections 2.7 and 3.6 build and verify — and no accuracy is reported in the text
  for the other two.
* The ssGSEA/immune-cell part of the chain includes a label-dependent step of its own (section 2.3
  keeps the immune cell types that differ between KC and Ctrl). It is inside the collapsed
  narrowing and is therefore not separated; had it been audited the L1 total could only grow.
* The low-expression gene filter is computed once over all 76 samples and held identical in every
  condition. It is label-free, so by plan §13 it is a deviation from the conditions of inductive
  evaluation rather than an overestimate, and it is recorded in `meta.yaml:noted_not_audited`
  rather than separated out.

## Paths

`studies/N0266/prepare.py`, `studies/N0266/pipeline.py`, `studies/N0266/run.py`,
`studies/N0266/grid.py`, `studies/N0266/external.py`, `studies/N0266/results.json`,
`studies/N0266/a0.json`, `studies/N0266/external.json`, `studies/N0266/prepare_check.json`,
`tests/test_N0266.py`, `results/reproduction/N0266_metrics.tsv`,
`results/predictions/N0266.tsv.gz` (and `N0266_labelled_design.tsv.gz`), with the intermediates
and checkpoints under `/data/rba4/processed/N0266/`.
