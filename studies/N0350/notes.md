# N0350 — the paper that published both arms, in the same sentence

## Why this study matters more than its delta

Almost every paper in this audit reports one number. This one reports two, for the same task, in consecutive
sentences:

> "For the classification of dengue disease phases, 2-level cross-validation using all of the data on the HG
> focus chips returned a Normalized Accuracy Estimate = 88%. The 1-level cross-validation returned a top
> model which used 65 variables and yielded a Normalized Correction Rate of 91% (Figure 2a)."

The 88% is the nested estimate. The 91% is the same pipeline with the model chosen on the very
cross-validation that reports the accuracy. The 91% is also the **section heading** — "Genomic signatures
predictive of 3 dengue disease phases with 91% accuracy" — and the next sentence repeats it as a finding
about the data ("These results showed that a set of 65 variables classified early acute, late acute and
convalescent phases with an accuracy of 91%"), while the 88% is stated once and never used again. (In the
paper's favour: neither number reaches the abstract, which claims the two phases and their markers rather
than a classification accuracy.) The Methods are explicit about which number is which:

> "For the 2-level cross-validation, an 'inner' cross-validation was performed to select predictor variables
> and optimal model parameters, and an 'outer' cross-validation was used to produce overall accuracy
> estimates for the classifier. Following the 2-level cross-validation method, the 1-Level Cross-Validation
> was used to evaluate multiple models and to select the best model to deploy."

So the authors ran the correct procedure, obtained the correct number, and then reported the other one. That
makes this the audit's one case where the published record contains its own ground truth: the paper states
what the leak is worth (3 pp) and the audit can check that statement independently rather than only estimate
it. **L6 at evidence level E1**, plus the ANOVA variable filter whose scope relative to the loop the Methods
do not state (L1, E2).

## What reproduces

GSE43777 is a SuperSeries split by platform; the HG-Focus part (GPL201) is the one the published 91% is
about — "using all of the data on the HG focus chips" — and gives **168 samples and 8,793 probe sets**, the
paper's own probe-set count, in three phases: 47 early acute, 73 late acute, 48 convalescent.

Reading the deposit took one fix worth recording: GEO stores this series' `!Sample_characteristics_ch1`
blocks in inconsistent order across samples, so the usual positional parse silently mislabels. `prepare.py`
searches each sample's blocks by field name instead, and `prepare_check.json` carries the resulting counts.

The candidate bank is the paper's own, verbatim:

> "The best classification model was determined by running the following classifiers: K-nearest neighbors
> with 1–25 neighbors, Nearest Centroid, Discriminant Analysis, and Support Vector Machine."

That is 25 + 3 = 28 classifiers, crossed with seven variable-set sizes including the published 65, giving 196
candidate models — the grid that condition A picks from on the reporting loop and condition B picks from
inside each training fold. Partek's "Normalized Correction Rate" and "Normalized Accuracy Estimate" are read
as class-averaged rates, so the primary metric is balanced accuracy; the word "Normalized" is the only
evidence for that reading and it is recorded as an assumption. Nothing turns on it: with 47, 73 and 48
samples in the three phases the two metrics agree to within 0.2 pp in every condition (A 0.9190 balanced
against 0.9173 plain, B 0.8853 against 0.8833), and both are recorded for every condition.

Two settings the paper does not give take their defaults and are recorded as assumptions: the number of outer
folds (10, stratified — the plan's convention for an unstated setting; Partek's own default could not be
confirmed from a citable source) and the inner fold count (5). Both arms use the same folds, so the Delta does
not turn on either.

## What this audit cannot separate

**The RMA step.** The paper's normalisation is a multi-array procedure fitted over every sample —

> "RMA consisted of 3 calculation applications that address background correction, normalization of the
> quantiles, and median polish summarization."

— and the deposited series matrix is the *output* of exactly that, so no condition here can refit it inside a
fold. The raw CELs do exist (GSE43777_RAW.tar, 706 MB, both platforms together), so this is a scoping
decision and not an unavailable-data one; it is recorded as not done, with reason code `COMPUTE`. Two other
studies in this slice (N0419 and N0431) isolate all-array RMA directly, and N0431 isolates it with nothing
else attached, so the path is not left unmeasured by the audit as a whole.

**The repeated measures, which the paper does not address at all.** The 168 samples come from **50
subjects**: 44 contribute three samples each and 6 contribute six, because the design follows the same
patient through early acute, late acute and convalescent phases. Under any cross-validation that splits
samples rather than subjects — which is what the paper did and what conditions A and B both do — the same
patient's other visits sit in the training set while one of their visits is scored. Predicting "which phase
of their own illness is this" from a sample whose donor the model has already seen in two other phases is a
different and much easier problem than predicting the phase of an unseen patient.

This is **not** in the paper's stated leak classes and not in the queue, and it is not folded into A or B,
which must stay comparable. It is run as a separate pair, `A_group` and `B_group`, with folds grouped by
subject, and it bears directly on what the paper can claim: the 91% and the 88% are both sample-level
figures, and the subject-level numbers are what a clinic would see.

## Repetitions

A and B run at the plan's floor of 20 repetitions. The four C/K conditions run at 5, recorded with reason
code `COMPUTE`: a single repetition of all six conditions is about 5,900 s of single-threaded work (A alone
is 71 s and B 175 s per seed when `oof` is given eight cores, but inside `run_conditions` each job is
single-threaded), and the C/K decomposition needs only to separate the two paths, not to carry the headline
interval. The subject-grouped pair runs at 5 for the same reason.

## The result

Both published numbers come back:

| | published | here |
|---|---|---|
| **1-level CV, the headline (condition A)** | **91%** | **0.9190 balanced accuracy, 0.9173 accuracy** |
| 2-level nested CV (condition B) | 88% | 0.8853 balanced accuracy, 0.8833 accuracy |

0.9 pp and 0.5 pp: `reproduced` on the plan's threshold, and reproduced on *both* arms of the paper's own
comparison, which is what makes everything below checkable rather than merely plausible.

**Delta A − B = 3.4 pp balanced accuracy [−0.5, 7.3]** over 20 repetitions of a 10-fold stratified
cross-validation. The paper's own two numbers differ by 3 pp. The audit measures the size of this paper's
leak independently and agrees with the paper's own arithmetic.

The decomposition says the whole of it is the model choice:

| condition | balanced accuracy | what leaks |
|---|---|---|
| A | 0.9190 | the ANOVA filter and the choice among 196 models |
| K_tuning | 0.9162 | only the model choice |
| C_anova | 0.9162 | only the filter corrected |
| C_tuning | 0.8870 | only the model choice corrected |
| K_anova | 0.8870 | only the filter |
| B | 0.8853 | nothing |

A − C_tuning is 3.33 accuracy points and A − C_anova is 0.24 [−1.8, 2.4]; the interaction is −0.06 points,
so the two paths are additive and one of them is inert. The filter keeps 100 to 400 of 8,793 variables and a
three-phase transcriptional signal survives either scope; selecting among 196 candidates on the loop that
reports the score does not.

**The subject grouping changes nothing.** A_group 0.9196 against A 0.9190, B_group 0.8964 against B 0.8853 —
the corrected arm is if anything marginally better when the folds respect the 50 donors. The phase signal is
not a patient-identity signal. A repeated-measures design is a reason to check and was not a reason to
assume inflation here.

**Conclusion: Maintained**, by the plan's rule applied in its order — A0 reproduced, the Delta interval only
7.8 pp wide, both arms far above chance, Delta below 5 pp and B keeping 94% of A's margin over chance.

And Maintained is not the point. Delta 3.4 pp is outside the plan's 2 pp no-change band, so the leak is real
and measurable; it is small next to a strong biological signal. What this paper shows is a **reporting**
failure, not a modelling one. The honest estimate was computed, was published, and then lost to the larger
number in the section heading and in the sentence that turned it into a finding. 正しい手順を踏んだのに、
報告したのは踏まなかったほうの数字だった。
