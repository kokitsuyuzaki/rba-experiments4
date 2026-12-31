---
title: "What changes when published life-science machine-learning benchmarks are rebuilt without preprocessing leakage"
subtitle: "Interim report of a retrospective audit"
date: 2026-12-31
bibliography: references.bib
csl: csl/nature.csl
---

## Abstract

Preprocessing steps that learn from data — scaling, imputation, batch correction, feature selection, matrix and
tensor factorisation, synthetic over-sampling — are often fitted on an entire dataset before cross-validation,
so that every held-out sample has already shaped the features and the coordinate system in which it is later
predicted. How far this moves the numbers in the published life-science literature is not known. We searched the
open full text of 18,509 papers, read 17,329 of them by machine, triaged 520 by hand and
rebuilt 59 benchmarks from their own deposited data, comparing the authors' order of operations with
an otherwise identical analysis in which every fitted step is confined to the training part of each outer fold.
The two runs share samples, folds, seeds, algorithms, hyperparameter grids, search budgets and metrics, so the
only thing that differs between them is which samples each fitted step saw, and — for a paper that chose a
feature count, a rank or a model on the folds it reported — where that choice was made. A paper whose two runs
cannot be scored on the same samples is reported on its own and kept out of every pooled statistic. Single-step conditions separate the contribution of each step. Across the papers rebuilt so far the correction moves the headline accuracy-type result by a median
of 1.7 points (interquartile range 0.0 to 3.1) and the area under the ROC
curve by a median of 0.9 points (-0.0 to 3.8), with the largest change in any bounded family 34.5 points, in the accuracy family. Papers whose own metric has a different scale are not covered by either median: the largest such difference is a published Matthews correlation of 0.90 for a cheminformatics / QSAR classifier falling to 0.71, which is close to the value that paper's own external test set had already reported. Of the 58 papers whose two
runs are scored on the same samples,
52% move by less than two points, 41% fall by more and
7% improve by more. Only 9 papers so far put several methods on one
dataset and metric; across them 9 of 27 method pairs change order and the best
method changes for 2, but every reversal comes from 2 of those papers,
so this is an observation and not yet an estimate. The effect is therefore neither universal nor negligible, and its size is a
property of the individual analysis rather than of the leakage path alone — which is the reason it cannot be
anticipated, and why the finding that most numbers moved little is not an argument for leaving the steps
outside the folds. A paper's number and a paper's conclusion do not stand or fall together: of 58
papers, 18 keep one and lose the other, 8 of them keeping a headline number
that moves by less than two points while the conclusion built on it does not survive. What decided the size of the movement
was not how many samples a fitted step saw but **whether it was allowed to see the outcome**: the largest
single-step effect, 41.5 points, belongs to a batch correction given the labels in its design
matrix, while the largest effect of any step fitted on the inputs alone is 4.2 points. This is an interim report: the audit
continues, and every number here is regenerated from the deposited tables.

## Background

A predictive model is useful only if it works on data it has not seen. Cross-validation is the usual way to
estimate that: the samples are divided into parts, the model is built without one part and judged on it, and the
procedure is repeated until every sample has been judged once. The estimate is honest only if everything the
prediction depends on was built without the sample being predicted.

Most analyses of biological data do not go straight from measurements to a model. Values are put on a common
scale, missing entries are filled in, differences between batches or sites are removed, features that vary little
are dropped, and the many thousands of measured quantities are reduced to a manageable number, either by keeping
the features that differ most between the groups or by replacing them with a few components, factors or
embeddings. These steps are not neutral descriptions of the data: each one is fitted, and what it learns depends
on which samples it was given. When they are carried out once on the whole dataset and the cross-validation is
wrapped around the modelling step alone, every held-out sample has already contributed to the features, the scale
and the coordinate system in which it is later predicted.

That this inflates the estimate has been known in genomics for more than twenty years, since Ambroise and
McLachlan showed that selecting genes on all samples before cross-validation drives the cross-validated error
estimate far below the true one, towards zero even where the classes carry no signal [@ambroise2002], and it has been rediscovered in neuroimaging as circular analysis
[@kriegeskorte2009], in model selection as the bias of choosing hyperparameters on the same folds that report the
result [@varma2006], in unsupervised preprocessing [@moscovich2022], and in a survey of leakage across many fields
of applied machine learning [@kapoor2023]. What is not known is how much it matters for the literature as it
stands: how far the numbers that readers see move when the same analysis is rerun with its fitted steps confined
to the training samples, which steps are responsible, and whether the comparisons that papers draw their
conclusions from — this method beats that one, these features are biomarkers, this signature predicts survival —
survive the correction. The answer cannot be read off a simulation, because it depends on how much real signal
each dataset carries, and it cannot be read off a single reanalysis, because the effect ranges from nothing to
everything.

Two recent studies come close. One applied a global-versus-nested comparison across fifty radiomics datasets and
found that over-sampling before the split inflated the area under the ROC curve substantially [@garciahidalgo2026];
another inspected the code of thirty-two drug-response methods and found leakage in most of them [@asiaee2026].
Neither rebuilt the original analyses from the original deposited data to ask what the published claims become.
A third kind of precedent exists and should be named: authors who correct their own earlier analysis. One
rectal-cancer transcriptomic study states that its prior version contained exactly this leakage and presents
itself as a corrective reanalysis, though it does not report the uncorrected arm beside the corrected one
[@mirghayed2026]. Its corrected pooled out-of-fold area under the ROC curve is 0.987, a figure those authors
themselves decline to read as a generalisation estimate, calling it "biologically implausible" in a 46-patient
cohort; with no uncorrected arm reported beside it, that paper establishes neither that the correction was
costly nor that it was cheap, which is exactly the gap a reproduce-then-correct design exists to close. That is what we do here, across papers rather than within
one. The contribution is the design — reproduce first, then correct one step at a time, on
each paper's own data with its own metric — rather than the number of papers, and nothing in this report should
be read as the first demonstration that the mechanism exists.

## Results

### What the search found and what could be rebuilt

Twelve full-text queries over six publication periods reported 36,619 matching records, of which 20,567 were retrieved: 16,052 were left unretrieved by the per-query cap described in the Methods, which is a limit of this search and not a selection on content. 18,509 remain after merging on
identifier and normalised title and removing reviews, editorials, letters, comments, errata and retractions. Full
text was retrieved for 17,329 of them. A sentence-level screen for a fitted step placed before, or applied
across, the evaluation split flagged 3,271 papers for reading. Of the 520 read in full
so far, 103 were eligible, 393 were excluded and 24 could not be decided.
Grouping the 393 recorded reasons by the kind of obstacle they describe, rather than setting one
code against another, access accounts for 144 of them — data behind an application we did not
make, data that is not public at all, a dead link, a matrix deposited only after the step we would have had to
refit, or labels that cannot be matched to samples. The design and reporting of the analysis account for
144: 72 papers carry no out-of-sample estimate that a correction could
change, 65 turned out to handle the step correctly, and the rest do not specify the
procedure closely enough to rebuild. A further 96 are outside the scope of an audit of applied
life-science prediction — method, tool and benchmark papers, reviews and tutorials, and studies in other
fields that the full-text queries returned — and this is a residual category holding several unrelated
reasons, so it should not be read as a count of method papers. Compute ruled out 7. The
full breakdown by individual code is in Supplementary Table S9.

![The audit. (a) The two orders of operations compared for every paper. In A, each step that learns from data is fitted once on all samples and the cross-validation is wrapped around the model alone, as the paper describes; in B the same steps are fitted inside the training part of each outer fold and applied unchanged to the held-out samples. Everything else is shared: the samples, the folds, the seeds, the algorithm, the hyperparameter grid, the search budget and the metric. (b) The number of papers surviving each stage of selection, on a logarithmic scale. (c) Leakage paths recorded in the ledger; a paper with several paths contributes to each. (d) The research fields of the papers rebuilt so far.](/home/ubuntu/rba-experiments4/manuscript/figures/fig1.png){width=100%}

The study ledger holds 72 papers with their evidence recorded — the eligible papers from the triage
together with the seed candidates and the special cases carried from the start of the project — and
59 of them have been rebuilt and evaluated end to end, across 18 fields. Of
those, 7 were rebuilt from the authors' own code and data, 18 reimplemented from the
text on the authors' data, and 33 reimplemented with an assumption about a setting the paper does
not state; the remaining 1 carries a compound code, having been rebuilt from the authors' code
for the reproduction and reimplemented for the comparison. The fidelity code records how a paper was rebuilt, not how closely its number was matched; the
published value beside the reproduced one is in Supplementary Table S5. Of the rebuilt papers, 1 is kept out of every
pooled statistic, because its two runs cannot be scored on the same samples; the reason is recorded in
Supplementary Table S4 and the paper is reported on its own below. Availability decided which papers reached this stage, and the
set is therefore purposive: it supports statements about how much the numbers move in the analyses we could
rebuild, and not an estimate of how common leakage is in the literature.

One further criterion shaped the set and is stated here because an unrecorded exclusion is indistinguishable
from a convenient one. Where an eligible paper would have been one more instance of the combination that already
dominates the queue — batch correction, a univariate screen and a penalised Cox model on bulk transcriptomics from
TCGA or GEO, which is what most of the queue already holds — it was held back in favour of a paper bringing a
field or a mechanism the audit had not yet covered. Three eligible papers are currently held on that ground
and are listed as such; none was held on the size of the effect we expected, which is never a selection
criterion anywhere in this work, and each remains available if that cell needs filling. The effect of the
criterion is to make the set broader than a purely opportunistic one and, for the same reason, less
representative of what the literature's most common analysis looks like — bulk transcriptomics is over half of
the eligible records and under half of what was rebuilt.

### How far the headline numbers move

![What correcting the leakage does. (a) Each paper's primary comparison, with the value under the published order of operations on the horizontal axis and the value when every fitted step is confined to the training folds on the vertical axis; the dashed line is equality, and the colour gives the metric family. (b) The difference A − B, separately for each metric family; the vertical tick is the median. Positive means the corrected run performed worse. (c) The same papers as segments running from the leaky value to the corrected value, coloured by direction. (d) The share of papers that dropped, held or improved, at the pre-specified unchanged band of two percentage points and at the one- and five-point sensitivity analyses.](/home/ubuntu/rba-experiments4/manuscript/figures/fig2.png){width=100%}

Figure 2 shows every rebuilt paper as a pair: the value under the authors' order of operations and the value when
the same analysis confines each fitted step to the training folds. Differences are reported so that a positive
value means the corrected run performed worse, and metric families are never pooled. For a metric bounded in
zero to one the difference is given in points of that metric; for an unbounded error, where a point has no
fixed meaning, it is given as a percentage of the error itself. The share of papers that moved by more than a
given band is a count of papers, each judged on its own family's scale, and not an average across families. For accuracy-type metrics the
median difference is 1.7 points over 24 papers (interquartile range 0.0 to
3.1, largest 34.5); for the area under the ROC curve it is 0.9 points
over 18 papers (-0.0 to 3.8, largest 19.6).

Pooling only the direction of the change, over the 58 papers with a representative comparison,
41% fell by more than two points, 52% stayed within two points and
7% improved by more than two points.
Widening the band to five points leaves 19% dropped and 81% unchanged;
narrowing it to one point leaves 52% dropped and 36% unchanged. In
1 of these papers the two arms are identical by construction, because the leaking step
does not touch the target the paper's primary comparison is scored on; dropping it leaves
51% unchanged over 57 papers, so the share does not rest on that free
pass. The distribution is strongly right-skewed: most corrections change little, and a minority change a great
deal. Several of the unchanged papers are small leave-one-out studies in which a single sample spans the whole
two-point band, so "unchanged" there means the comparison could not have resolved a difference of that size
either way.

### A paper that had already measured it

One paper lets the audit's central construction be checked against a number its own authors computed. It
reports both arms, in consecutive sentences: two-level cross-validation over all its data returned 88 per
cent, and the one-level analysis — the model chosen on the same cross-validation that reports it — returned
91 per cent, which is the figure in its section heading. The difference between a paper's leaky arm and its
corrected arm is exactly what this report calls A − B, and here it had been published before we began.

Rebuilt from the deposited arrays, both arms reproduce: the leaky arm gives 91.9 per cent balanced accuracy
against the published 91, and the corrected arm 88.5 against the published 88. The measured difference is
**3.4 points, interval −0.5 to 7.3**, against the 3 points the paper's own two numbers differ by. Essentially
all of it is the model choice (correcting that alone costs 3.3 points; correcting the ANOVA filter alone
costs 0.2, interval −1.8 to 2.4), and the two paths are additive to within a tenth of a point — the one place
in this audit where they are.

We draw two things from this. The first is a validation that does not depend on us: an independent
computation of the same quantity, by the authors of the analysis, in the same paper, agrees with the audit's
to within half a point. The second is about what kind of failure this is. The honest estimate was computed,
published, and then not used: the number that reached the section heading, and the number a reader carries
away, is the larger one. Nothing was hidden and nothing was wrong with the modelling. What went wrong is
which of two correct numbers got to be the result — which is a failure of reporting, and the only kind of
failure in this audit that costs an author nothing to avoid.

### Which step is responsible

![Which step the difference comes from. (a) The contribution of each leaking step on its own, taken from the conditions that leave one step as published and correct the rest; points are coloured by metric family and the median is taken within a family, never across families. (b) The same effects grouped by what the step is allowed to see: the labels, or only the inputs. (c) Median contribution by step and downstream model; cells without a paper are left blank rather than drawn as zero. (d) The number of papers behind each cell of (c).](/home/ubuntu/rba-experiments4/manuscript/figures/fig3.png){width=100%}

266 single-step conditions, covering 70 named steps that fall into
10 families, separate the contribution of each fitted step from their joint effect
(Figure 3). Taking each paper at its own primary dataset and metric, the division that holds over the most
papers is not between named techniques but between what a step is allowed to see while it is being fitted.

A step fitted on the inputs alone — scaling, normalisation, filtering, imputation, a decomposition, a batch
correction told only which batch each sample came from — never learns anything about the outcome. Over
57 such conditions in 35 papers the median effect is
0.00 points and **the largest is 4.2**. A step that is allowed to see the
labels — feature selection, the choice of a threshold, a feature count, an epoch or a model on the reported
folds, and a batch correction whose design matrix was handed the outcome — has a median of
1.56 over 39 conditions in 29 papers and
**a largest of 41.5**. Synthetic resampling, which manufactures rows from the labelled
training set, sits between them at a median of 1.09 with a largest of
18.8. Points of one metric are not points of another, so the same split within the
accuracy family alone gives 0.00 against 1.56 at the median and
4.2 against 41.5 at the maximum, and within the AUROC family
-0.01 against 1.18 and 1.3 against
20.1; the pooled figures are given only where all three groups are pooled the same way.

Two cautions belong with that result rather than after it. The first is that a median is a statement about the
typical case and not about the case in hand: the inputs-only maximum is small but it is not zero, and the
largest effect in this whole audit is a batch correction, a step most readers would file under harmless
preparation, in a design that had been given the class labels. The second is that the grouping is only as good
as the audit's reading of each pipeline. Two batch corrections here were classified by what their design
matrix contained rather than by the name of the function, which moved them from one side of the split to the
other and changed the inputs-only maximum by a factor of ten. A reader applying this division to their own
analysis has to make the same judgement about their own code, and the step that makes it unnecessary is to fit
everything inside the fold. The comparison between individual families rests on a handful of papers each, as
Figure 3d shows, and is a description of what has been measured rather than an estimate. Where several paths
coexist their effects are not additive — in one paper correcting a single step moves the result past the fully
corrected arm — so the single-step conditions are reported alongside the joint difference and never summed.

### How the result holds up under the pre-specified sensitivity analyses

The plan names five subsets to recompute the primary comparison over, fixed before the results were seen. All
58 papers give medians of 1.7 points in the accuracy family and
0.9 in AUROC. Excluding the papers whose order of operations was settled only by released code
rather than by the text leaves 56 and gives 1.5 and 1.1;
excluding those reimplemented from the text with assumptions about settings the paper does not state leaves
25 and gives 1.4 and 1.1; excluding those evaluated on a single
split rather than a cross-validation leaves 32 and gives 2.2 and
0.9; and restricting to papers whose published number we reproduced leaves
36 and gives 2.2 and 1.7. No subset moves the conclusion
that the median correction is small and the tail is long, and the subsets that cut the set roughly in half do
not move the accuracy median by more than a point. Supplementary Table S10 gives every family in every subset.

Repetition counts are a genuine departure to record. The plan asks for 20 repetitions of a randomised scheme,
reducible to 5 with a recorded reason. 9 of the papers use a deterministic scheme — leave
one out, or a split the paper itself publishes — where there is nothing to repeat. Of the rest,
30 meet the floor and 19 do not, 5 of them falling below
even the reduced floor, with a minimum of 2. In every case the reason is the cost of a single run
on a shared machine, and in every case the same folds and seeds are shared between the conditions being
compared, so the deficit widens the intervals rather than biasing the difference. The per-paper counts are in
Supplementary Table S6 and the deviations are listed in the amendments file.

### What else was wrong with the headline

Confining the fitted steps to the training folds repairs one defect, and in several of these papers it is not
the largest one. Three cases from a single batch of four make the point. In the first, the number the abstract
leads with is a resubstitution figure: the training accuracy, not the held-out one, and the paper prints both.
In the second, the headline statistic is given as an area under the curve read off a calibration plot, with no
time horizon stated; a calibration plot has no such area, and which quantity was reported had to be settled by
elimination against the refit before the paper could be compared with anything at all. In the third, the
abstract's figure is computed on the whole cohort rather than on the paper's own held-out half, and in this
reproduction that choice alone costs 3.1 points — nearly twice what the leakage costs.

The same batch supplies the clearest instance of a defect that no fold boundary can reach. One paper's 5,434
rows contain **453 distinct predictor patterns and 466 distinct records**: of the 262,144 patterns its
eighteen non-constant binary symptoms could take, only 453 occur, so each row appears about twelve times. A held-out row is therefore
almost always an exact copy of a training row, and the reported 98 per cent is what a model scores for having
memorised 453 patterns. The three leaking steps in that paper are, correspondingly, worth nothing at all. We
verified the counts ourselves from the prepared matrix rather than taking them from the text.

A second paper in the same batch shows the other way a published result can be solid in every respect the
audit measures and still not mean what it appears to. That paper is exemplary on reproducibility — the code
runs, the data is deposited, and every number the audit can check comes out right to the digit, including the
1,075 proteins its random-forest importance threshold retains. But refitting that same selector on the same 53
samples with the same labels, **changing only the forest's random seed, reproduces the published list at a
Jaccard of 0.144**, against about 0.075 for two random subsets of the same size drawn from the 7,124 proteins.
The published signature is therefore barely more reproducible than chance, and confining the selection to the
training fold (Jaccard 0.123) changes almost nothing about that. No amount of attention to the fold boundary
repairs a threshold set by the mean importance of a forest grown on 53 samples and 7,124 features, where no
single protein can earn a stable importance in the first place. The leakage in that paper is real, visible in
the released code, and the least of what is wrong with the analysis.


A fourth case makes the same point about a paper whose preprocessing turned out to be clean. Its released code
splits before it oversamples, contrary to its own Methods text and its own figure, and the deposited training
and test matrices settle which is true: the training matrix lies exactly in [0, 1] and the test matrix runs to
−1.5 and 5.2, which is what a scaler fitted on the training rows alone produces. So the audit's instrument
finds almost nothing — correcting what remains moves the result by −1.1 points, in the direction of an
improvement. What it does find, incidentally, is larger: each islet was imaged at two glucose concentrations,
so the 1,932 rows are 966 cells counted twice, and the pairing is recoverable from the deposited numbering and
confirmed by a matched-versus-shuffled correlation of 0.981 against −0.036. Splitting by row rather than by
cell is worth **4.6 points** of the paper's metric, and leaving out whole islets 4.9 — four to five times
anything the preprocessing was worth. The paper's "area under a ROC curve" is also, on inspection of the
released code, balanced accuracy computed on hard predictions.

These are not findings about data leakage, and we do not count them as such anywhere in the aggregates. They
belong here because they bear on how the aggregates should be read. A reader who takes the median correction
in this paper as the size of the problem with a published number is reading only the part of the problem this
design was built to measure.

### Whether the apparatus earns its keep

The plan asks, of every paper whose claim rests on a comparison, whether the gap to a simple baseline survives
the correction. A baseline was therefore run wherever the claim required one: the same outcome, the same
folds and seeds, predicted by the plainest thing that could work — an untuned model on the untransformed
features, or a single clinical variable, or the mean of the training outcomes. 15 of the rebuilt
papers carry one.

The answer is not the one the leakage question would predict. In **6 of 15** the fully
corrected pipeline lands **below** its own simple baseline, and in **5** it is below even in the
authors' published order of operations — that is, before any correction was applied at all. Two of these are
worth naming because the baselines are so plain. In a leukaemia classification paper an untuned random forest
on the 22,283 raw probes, with none of the paper's scaling, oversampling or principal components, scores
98.6 per cent against the published 100 per cent and against the external comparator the paper reports itself
as surpassing; the whole apparatus is worth 1.4 points, which on 64 samples is under one sample. In a drug
response paper, predicting every test pair by the mean response of **its drug alone**, using nothing whatever
about the cell line, gives a pooled correlation of 0.83 against the published 0.88 — and the full model on
1,429 features is significantly *worse* than that baseline. The headline statistic is pooled over drugs and
cell lines, and the response varies far more between compounds than between cell lines, so it largely measures
which compound a row belongs to. That paper reports per-drug correlations in a figure for exactly this reason;
the pooled number is what it leads with.

This is a different failure from leakage and we keep it separate everywhere in the aggregates. It is reported
here because it changes how the leakage result should be read: a correction that recovers an honest estimate
of a pipeline's performance has not thereby shown the pipeline was worth building, and the audit can answer
both questions from the same runs while a reader checking only the first would conclude the opposite.

### A leak this instrument cannot measure

One paper in the audit sets a limit on the design itself, and the limit is worth stating rather than hiding.
Its oversampling procedure does not merely precede the split: it *constructs* it. The method clusters the
data, resamples within the clusters, and then, in the paper's own words, "the remaining samples are used as
the testing subset". The test set is therefore an output of the preprocessing. Nothing can be moved inside a
fold, because there is no fold boundary to move it inside of, and the audit's central measurement confirms
this in the only way it can: **A − B is 0.0000 on one dataset and −0.004 on the other**, both intervals
straddling zero. Reading that as "the leak was harmless" would be precisely wrong. The measurement is zero
because the leak is *substitutive* — it replaces the evaluation rather than contaminating it — and a
difference between two arms of a contaminated evaluation cannot see it.

What does see it is a different question, asked of the same data: take an honestly fitted model and score it
separately on each side of the partition the rule itself drew. On one of the two datasets the interior the
rule keeps is easier than the border it discards by **6.7 points of Matthews correlation** (0.948 against
0.881) — the procedure hands the evaluation the easier half. On the other it is 1.6 points *harder*, so there
the damage is not bias but variance: a single draw of 65 samples, 18.5 per cent positive from a dataset that
is 37 per cent positive, with no repetition at all. One procedure, two datasets, two different failures, and
neither of them visible in A − B.

We report this because an audit that only ever applies one instrument will only ever find what that
instrument measures. The A − B construction answers a precise question — what was the order of operations
worth — and papers of this shape are outside its domain. They are counted in the ledger, their reason is
recorded, and the diagnostic above is what the finding rests on instead.

### The papers that do it correctly, and say so

The audit's unit of work is a paper suspected of a leak, so it is worth stating plainly how many of the papers
read in full turned out not to have one. Of the 520 read so far, **65 were
excluded because the steps are handled correctly**, and in each case the ground for that decision is the
paper's own sentence naming the scope of the fit, recorded verbatim in the triage table alongside the
quotations that establish the opposite for other papers. Several state it step by step: one says that each
fold became the internal validation set while the remaining four were used for the differential expression and
the feature selection; another confines its selection to the training data explicitly and leaves only the
scaling in doubt. Two candidates the screen had flagged were resolved against the leak on inspection, one
because a centred log-ratio is a per-sample transform and therefore cannot carry information between samples
at all.

This is the audit's clean-practice comparison set, and it bears on the take-home message. The correct
procedure is not an ideal that papers approximate: it is something a substantial number of these authors did,
described in a sentence a reader can find, with no apparent cost to what they were able to publish. Where the
rest of this report measures what the wrong order of operations was worth, this count measures something the
measurements cannot — that the right order was available, and taken.

### Seeing the labels matters only where there is room

The label-visibility finding above needs one qualification, and the audit supplies it from a paper at the
opposite extreme. That paper's differential-expression screen is supervised in the strongest sense — it is run
on every sample, with every held-out patient's diagnosis in hand, before the folds are drawn. Correcting it is
worth **−0.0004 of AUROC**: nothing, in the direction of a trivial improvement. The reason is that its
candidate universe is 23 genes wide and it keeps 20 of them. Across 20 derivation sets the per-fold selections
overlap the all-sample selection at a Jaccard of 0.953, and 17 of the 21 genes ever chosen are chosen in all
20. There is nothing for the labels to tell the selection that the derivation set does not already say.
Compare the paper where the same kind of step is worth 41.5 points: it chooses three features out of 59,197.

A supervised step fitted on all samples is therefore not expensive in itself. It is expensive when the
selection has room to overfit, and the room is set by how many candidates the step chooses from and how
sharply they separate. Twenty of twenty-three has none; three of fifty-nine thousand is nothing but room. The
unstable step in that same paper is the one nobody would flag — an unsupervised correlation filter, which
produces 17 distinct selections in 20 folds at a Jaccard of 0.717, because its threshold falls in the middle
of that gene set's correlation distribution. The supervised step sees the answer and cannot use it; the
unsupervised step sees no answer and cannot be relied on.

This is the sharpest practical reading the audit offers, and it is not a licence either way. It does not say
that a supervised step on all samples is safe, because whether it is safe depends on a quantity — the room in
the selection — that an author cannot know before doing the analysis correctly and comparing. It says that
the quantity exists, that it is measurable, and that per-fold selection stability measures it without any
test set at all.

The same principle governs the choice of a model rather than a feature set, and the audit has it at both ends.
In one paper the reported operating point is the maximum of an accuracy-versus-feature-count curve read off
the same cross-validation that reports it — the textbook form of this leak, isolated here with no other path
present — and it is worth 3.0 points. In another, the identical mechanism is worth nothing, because the curve
is flat: seven of its 168 model sizes sit within one point of the maximum and fifteen within two. Taking a
maximum over candidates that barely differ costs what the differences are worth, which can be nothing. This
was visible only because the plan required the whole curve to be reported rather than its maximum, and it is
the reason the plan required it.

### What the authors said about their own leaks

Several of these papers describe a leakage path of their own, either as a stated limitation or as a plain
methods sentence, and the audit can ask whether the step they describe is the step that mattered. In
3 papers where a described step and an undescribed step were both measured separately, **the
described step was worth at most 0.3 points and the undescribed step as much as
51.6**. Only one of the three frames its own step as a risk: its limitations say that the
feature ranking was computed on the entire dataset before cross-validation and that this "introduces a risk of
data leakage and potential overfitting". Correcting that step alone changes nothing, and the whole of the
effect is a feature-count sweep reported on the same folds, which the paper does not mention. The other two
state what they did without calling it a problem — one normalises all 348 arrays together in a methods
sentence, where the effect is zero and the whole difference is the p-value cutoff chosen on the full cohort;
the other says verbatim that it min-max normalised the training and test sets jointly, a path worth
0.1 points, while the surrogate variable analysis it does not mention is worth
51.6. We do not claim these authors overlooked a risk they had weighed: in two of the three
the transparency is in the methods, not in a caveat, which is itself the useful observation, since a reader
scanning limitations paragraphs for leakage would have found only one of the three steps and it is the inert
one.

One paper goes further than naming its step: it apologises for it, in a sentence that states exactly what the
correct procedure would have been — "Ideally, the mean and standard deviation from the training set would be
applied to the test data, but this was not possible due to standardization being done independently for each
of the three training datasets prior to merging." Confining that standardisation to the training folds is
worth 0.6 points of external AUROC. Inside the paper's own cross-validation it is worth **minus 1.15 points
(interval −2.49 to −0.10)**: correcting the step the authors regret would have made their reported number
slightly *better*, not worse. The optimism in that paper is elsewhere entirely, in a place no limitation
mentions — its four evaluation models average between 0.862 and 0.901 external AUROC, so reporting the best on
the two datasets it reports is worth 1.35 points, and the per-dataset winners are named in the paper's own
text. This is the audit's cleanest demonstration that candour about a step is not evidence that the step was
the problem, and that a leak can run in the direction nobody expects.

The opposite case also occurs, and it is instructive. One paper's abstract advertises leak-free
cross-validation while its body lists four fitted steps outside the folds, calls them "an acknowledged,
partially unquantified source of optimistic bias", and bounds them on a single fold at 1.9 points of
F1. Repeating that over five folds and three seeds gives 1.9 points of the same metric: the
authors' own bound was accurate. What distinguishes this case from the three above is not candour — all four are candid — but
that these authors measured rather than reasoned.

The practical consequence runs the other way from reassurance. In every case here where a paper's own text
singles out one step, that step was not the one carrying the effect; three papers are too few to call this a
rate, but they are enough to show that expert attention and measured magnitude can come apart, and none of the
three could have been told apart by inspection. The ranking in this paper's own per-step analysis is likewise
an average over papers, not a rule for the next one. The procedure that does work is the one that does not require the ranking to be known:
fit every step inside the fold.

### A correction that is told the answer

Three of the papers rebuilt here share a mechanism that the usual framing of this problem does not cover. In
each, a batch correction was fitted across every sample — the ordinary leak — but it was also handed the
outcome as a covariate of its own design matrix, so the correction was told, for every sample including the
held-out ones, which class it belonged to. In the first, surrogate variable analysis was run over all samples
with a design of the class labels; the published accuracy is 1.00, the faithful reproduction
0.923, and confining the fitted steps to the training folds gives 0.578, a difference
of 34.5 points. Correcting that one step and nothing else costs 51.6 points,
which is more than correcting everything: the result lands below the fully corrected arm, because the surrogate
variables removed from the training folds alone also remove signal the model needs. Leaving that step leaking
while correcting everything else still returns 0.993. The published result is this one path almost
alone, and the two figures are reported side by side rather than summed. In the second, the batch correction was given the subtypes; the published error is zero, the
reproduction reproduces it, and correcting that step alone gives 15.0 points of error out of
the 15.8 total.

The second and third papers separate the two mechanisms, because their corrections can also be run across all
samples *without* the labels. Done that way, in both, the result is **worse** than fitting inside the fold, not
better. The ordering is the same each time: labels and all samples above in-fold, and all samples without
labels below it. So what inflated the published numbers was not the scope of the fit but the design: a
correction that is told the answer will remove the variation that does not agree with it.

The third paper is also the one that keeps the finding honest about its size. There the three arms are 0.958
with the labels, 0.947 in-fold, and 0.944 all-sample without them: the design is worth 1.3 points of AUROC,
against 34.5 accuracy points in the first paper. The mechanism is therefore not a fixed quantity of
inflation. What it is, consistently across three independent papers, is a *direction* — and in this third one
the corrected arm already stands at 0.947, so there is almost no room above it for a leak to occupy. That is
the same quantity, room, that governs the selection steps above. This matters practically because neither
analysis wrote the design matrix itself. All three called a published convenience wrapper whose documented
interface takes the class labels as an ordinary argument, and in each the leak is one keyword deep. In the
third the Methods state it outright — the correction was run "incorporating the AS/Control grouping variable
as a covariate" — so the step is not hidden; what is missing is any sign that its consequence for the
cross-validation was considered.

### What the simulations confirm

The real-data comparison cannot say what would have happened had there been no signal at all, so a grid of
175 synthetic settings was run at 50 repetitions each, varying the sample size, the number
of features, the class balance, the correlation between features and the number of features kept. In the
settings built with **no informative feature whatever**, selecting features on all samples and then
cross-validating the model alone reaches an area under the ROC curve of 1.000 at
20 samples and 10,000 features — a perfect classifier of noise — while the same pipeline
with the selection inside each fold returns 0.470. Across every null setting the corrected arm stays
between 0.439 and 0.530: it reports chance, which is the correct answer, and this is the
negative control the design requires.

The grid also shows what an unsupervised step can and cannot do. Fitting a principal-component decomposition
on all samples has a median effect of -0.000 over the 12 null settings, which is
the simulated counterpart of inputs-only steps costing close to zero in the real analyses — but its largest
effect over those same null settings is **+0.070**, which is several points of area under the
curve manufactured from pure noise by a step that never sees a label. An unsupervised decomposition fitted on
all samples is therefore not incapable of inflating a result; it is merely much less reliable at it than a
supervised selection, which reaches 1.000 in the same conditions.

Where a real signal is present the medians order the steps as supervised selection +0.282,
synthetic over-sampling +0.070, decomposition +0.029 and standardisation
+0.001. That is the same broad separation the rebuilt papers show between steps that see the
labels and steps that do not, but it is not the same ordering step by step: in the papers over-sampling sits
above selection at the median, and the simulation has no batch-correction arm at all, which is where the
largest real effect in this audit was found. Supplementary Figure S1 gives the full grid. The simulation is a
check on the machinery and on the direction of each mechanism; the size of the effect in any real dataset is
not read off it.

### Whether the same features are chosen

A paper's number can survive the correction while the features it names do not. Where the rebuilt analysis has
a selection step and we could measure both, the set chosen inside a fold overlaps the set chosen on all samples
at a Jaccard index between 0.12 and 0.97 (median 0.67 over 12 measurements in 10 papers); every
value and the sentence of the study record it came from are in `results/tables/selection_stability.tsv`. The
two ends of that range are instructive. At the stable end a filter whose ranking barely depends on which rows
it sees reproduces almost the same list in every fold, and the correction costs nothing. At the unstable end a
selector returns a list that overlaps the published one little more than two random subsets of the same size
would, in which case neither the leaky nor the corrected list is a finding. Stability and performance move
independently: the paper with the largest performance difference is not the one with the least stable
selection.

### What the size of the change travels with

![What the size of the difference travels with. The difference A − B against (a) the number of samples, (b) the number of features per sample, (c) the fraction of features the selection step keeps, and (d) the number of leakage paths the paper contains. A rank correlation is shown only where at least ten papers contribute; otherwise the panel states the count, and a panel with no paper reporting the quantity is empty.](/home/ubuntu/rba-experiments4/manuscript/figures/fig4.png){width=100%}

Figure 4 relates each paper's difference to the number of samples, the number of features per sample, the
fraction of features kept by the selection step, and the number of coexisting leakage paths. The analysis plan, fixed before any paper was rebuilt and deposited with this report, requires
at least ten papers before an association is estimated at all; panels that clear it carry a rank correlation and
panels that do not state the count instead. The panel for the fraction of features kept by the selection step
carries only the papers whose own results file records that count unambiguously — 20 of them,
which clears the floor; a count inferred from the size of a paper's input matrix would not be
the same quantity, so it is left out rather than estimated, and the panel is the sparsest of the four for that
reason rather than because fewer papers select features. At this size every one of these estimates is provisional, and none
is used to support a claim in this report.

### Decompositions, and the cases with no corrected analysis

Placing a held-out sample in a space built from the training samples is part of a decomposition method, not an
afterthought, and we state the extension used for each: fixed centring, scaling and directions for principal
components; a fixed basis and non-negative least squares for non-negative factorisation; fixed non-sample
factors and core, with least squares on the sample-mode unfolding, for canonical polyadic and Tucker
decompositions. Each implementation was checked by confirming that it returns the training samples' own
coordinates when applied to the training rows.

One audited analysis admits no such extension. Its tensor is indexed by genomic interval, measurement group,
tissue and replicate, with no sample mode: what the classifier predicts is the pair of index values that
locates a cell in the array. A held-out cell's feature is a product of entries of the mode factors selected by
its own class, so choosing the entry is knowing the label, and removing the cell breaks the array's
rectangularity. Because the tissue mode has two levels, its factor is a two-by-two orthogonal matrix with one
positive and one negative entry, while the leading factors of the other modes are single-signed; the sign of
the discriminant feature is therefore the tissue label by construction. This holds on tensors of the same shape
filled with noise, and is visible in the paper's own published tables, whose leave-one-out errors lie entirely
in the measurement-group direction and are exactly invariant under exchanging the two tissues. We report this
as a structural result rather than substituting a different method, and it is excluded from the quantitative
summary above.

One case shows that the size of a preprocessing leak depends on whether the evaluation split is otherwise
honest. In a county-level epidemiological regression, feature elimination is run on all 3,141 counties before
the folds are cut. Under the random folds the paper reports, correcting that changes the error by
0.006 (-0.006 to 0.025) — nothing. Under folds that hold out whole
states, so that no county is predicted from its own neighbours, the same correction costs
0.062 (0.037 to 0.087), about 11 times as much and
an interval clear of zero. The two leaks are not additive but substitutive: where the split already lets
neighbouring counties inform each other, confining the elimination step removes information the model can still
obtain another way, and the correction appears free. Repairing one leak can therefore reveal another rather
than reduce the total, which is a reason to report the evaluation split alongside the fit scope.

A second case runs the other way. In a multi-site neuroimaging benchmark, harmonisation fitted across all sites
before the split is stated by the authors themselves as a limitation, and correcting it raises accuracy rather
than lowering it: the scanning site alone predicts diagnosis at 0.72 in that cohort, so the more completely the
site effect is removed, the lower the achievable accuracy. Here the leak is conservative, and a reader who
assumed that every correction lowers a number would have drawn the wrong conclusion.

### Whether the conclusions survive

![Whether the comparisons survive. (a) The rank of each method under the published order against its rank when corrected, for the papers that put several methods on the same data and metric; points are jittered. (b) The margin between the best method and the runner-up before and after correction, with papers whose winner changes drawn in red. (c) The share of method pairs whose order swaps, and the share of papers whose best method changes. (d) The verdict on each paper's own stated conclusion, by criteria fixed before the results were seen, over the papers whose two arms are scored on the same samples. The five categories are: Maintained, the paper's stated conclusion survives the correction; Attenuated, it survives but the advantage it rests on is at least halved or falls by five points or more; Reversed, it does not survive — a comparator overtakes the proposed method, or the published arm was above chance and the corrected arm's interval is not; Inconclusive, the comparison cannot settle it, because the reproduction of the published analysis failed or the interval is wider than twenty points and contains zero; Not assessable, the paper's claim is not a prediction measurement these conditions can score. The categories are applied in that order, and each paper's verdict names the clause it was reached by. A verdict of Maintained is a verdict on predictive performance, not on the paper's biological findings as a whole.](/home/ubuntu/rba-experiments4/manuscript/figures/fig5.png){width=100%}

![Representative papers in full. Each panel shows one paper's whole ladder of conditions for its primary comparison: the published order, the conditions that correct exactly one step (C), the conditions that leave exactly one step leaking (K), and the fully corrected analysis. The first panels are chosen by the kind of leaking step and not by how far the number moved; the last two are the largest and the smallest change observed. Papers are named by the identifier this audit assigns them; Supplementary Table S4 gives the digital object identifier, title and journal of each.](/home/ubuntu/rba-experiments4/manuscript/figures/fig6.png){width=100%}

Rankings appear to move more than the headline numbers do, on a base too small to measure. Only
9 of the rebuilt papers compare several methods on one dataset and metric. Taking each of them at
its own primary metric, 9 of 27 method pairs swap order when the leakage is
corrected and the best method changes for 2 of the 9. The reversals are not
spread across those papers: **all 9 of them, and both changes of winner, come from
2 papers (N0004, N0070)**, while the 9 pairs contributed by the other
7 do not reverse at all. Neither of the two is a clean demonstration. In the first,
N0004, the corrected arm's six methods all land between AUROC 0.997 and 0.999, so the order among
them is being read off a range narrower than the resampling noise, and the paper publishes no per-method
numbers to compare against — its figures exist only as panels. In the second, N0070, the four methods span
0.87 to 0.91 and **three of the four score higher after correction, not lower**: the leaking arm's best method
is BLR at 0.898 and the corrected arm's is LASSO at 0.911, with a margin at the top of about half a point
either way. A change of winner, in other words, does not require anyone's performance to fall. The observation
worth
recording is the mechanism rather than the rate: a method can lose its place in a benchmark while the published
accuracy of every method in it moves very little, because what the correction removes is shared across methods
unevenly. Every metric of every such paper is in Supplementary Table S8. Figure 5a and 5b show where each method lands and what happens to the margin at the
top. The verdict on each paper's own stated conclusion is adjudicated separately, by criteria fixed before the
results were seen and applied in the order the plan sets. 58 of the 58 papers
with a representative comparison have been adjudicated so far: 32 Maintained, 13 Inconclusive, 7 Attenuated, 5 Reversed, 1 Not assessable, with Figure 5d showing
the distribution. Reapplying the rule mechanically to the aggregated tables now contradicts
0 of those verdicts; when it was first run it contradicted one, where a paper whose
reproduction had failed had been recorded as Maintained because the difference between its arms was inside the
no-change band. The plan applies the clause on an unreproduced baseline first, so that verdict is now
Inconclusive and the band finding is kept as a note. A further 6 verdicts are flagged
rather than contradicted, because each rests on a clause the aggregated tables cannot evaluate and the plan
applies before the clause this check reaches: the Reversed clause fires when the published arm's lower bound
is above chance while the corrected arm's interval includes it, or when a comparator overtakes the proposed
method, and neither condition is a column of these tables. Each is checked in that paper's own record instead.
Two verdicts were changed during this audit because they had been recorded on grounds the plan's clauses do
not provide, in both cases the authors' and our own reading of what the result meant rather than the rule: one
moved to Reversed and one to Maintained, and each carries a note giving the plan's clause, the ground it had
been recorded on, and the fact that the plan was not amended to admit that ground. The remaining papers are not yet adjudicated, and a Maintained verdict
concerns predictive performance alone, not the whole of a paper's biological finding. Figure 6 shows the full ladder of conditions for representative papers, one per kind of leaking step
together with the largest and the smallest change observed.

Two reversals are worth stating in full, because they show the two different ways a conclusion can fail. In a
paediatric brain-tumour survival study, the claim is that a gene-expression signature improves on a clinical
baseline. The gene screen is run on the whole cohort, which the authors disclose. In their order the signature
reaches a concordance index of 0.735 against the baseline's 0.658, an advantage of +0.076
(+0.009 to +0.143); with the screen confined to each training fold it reaches 0.624, which is
-0.034 (-0.107 to +0.029) against the same baseline — nominally worse, with an interval
covering zero, and the integrated Brier score agrees. The whole of the claimed advantage over routine clinical
variables is the screen. In a multi-omics benchmarking study the failure is of a different kind, and this is
the paper held out of every pooled statistic above, because its two arms are not scored on the same cohorts:
the authors exclude one cohort after seeing its results, saying so themselves and calling it a delicate thing
to do. Its suspected pre-filter leak turned out not to exist; what was testable was the exclusion.
Restoring it leaves the method ordering intact — their method still ranks first — but the adjusted p-value
supporting its advantage moves from 0.031 to 0.330 and the interval of the mean difference comes to include
zero. The ranking survives; the evidence for it does not.

## Discussion

The correction is not a uniform tax on published performance. In the analyses rebuilt so far it leaves most
results close to where they were and moves a minority a long way, and in a few cases the corrected estimate is
higher than the leaky one, which is what should be expected when a step fitted on the whole dataset dilutes a
training-set-specific advantage rather than manufacturing one. Reporting only the cases that fell would
misrepresent the distribution, and we report all three directions by the same standard.

The correction is also not the only reason a published number can be optimistic, and in at least one rebuilt
paper it is not the main one. That paper reports the mean of its per-dataset areas under the ROC curve across
eight validation series, four of which are either the training series itself or series of ten to fourteen
arrays that every candidate model classifies perfectly. Rebuilt faithfully, its best model reaches
0.997 by that statistic and 0.943 when the same samples are pooled into one curve: a gap of
5.4 points, produced by the choice of how to aggregate and larger than either of the two leaks we then
measured in it. An audit of fit scope alone would have passed over it.

Three consequences follow for practice. First, the order of operations belongs in the Methods section as
explicitly as the model and the metric: a large part of the ambiguity we met was not disagreement about what is
correct but silence about what was done. Second, the single-step effects divide on whether the step was
allowed to see the labels rather than on which technique it was: supervised selection, a count or threshold
chosen on the reported folds, and a batch correction given the outcome in its design matrix all reach a
substantial size in some paper, while the same techniques fitted without the labels cost almost nothing
anywhere. The largest single-step effect we measured is not a feature selection at all; it is a batch
correction, which is the family a reader is least likely to suspect. The comparison between individual
techniques rests on a handful of papers each and is not established, but it is already enough to say that
confining only the step named "feature selection" cannot be assumed sufficient. Third, a performance drop is a statement about an estimate, not
a verdict on a paper's biology: a signature whose cross-validated accuracy falls may still be a real signature,
and we classify each paper's conclusion separately from its number.

### What this result is not

That most of these numbers barely moved is not a reason to go on fitting preprocessing outside the folds. The
two are separate questions, and the second does not follow from the first. Four things stand in the way of
reading this report as a licence.

Nobody can tell in advance which case they are in. The distribution is right-skewed: most corrections change
little and a minority change a great deal, and the papers that moved a long way were not distinguishable
beforehand from the papers that did not. Whether a leak costs anything depends on how much real signal the
data carries, how imbalanced the classes are, how stable the selection is, and whether the split is honest in
other respects — none of which an author knows before doing the analysis correctly and comparing.

The number and the conclusion do not stand or fall together. Of 58 papers, 18 keep
one and lose the other, and 8 of those keep a headline number that moves by less than two
points while the claim built on it does not survive: a signature's advantage over routine clinical variables
disappeared, the statistical support for a benchmark winner evaporated, a method lost its place in a ranking.
The two are near enough the same rate overall that we do not claim conclusions move further. The point is that
checking only whether the reported accuracy would have changed answers a question the paper's own argument
does not turn on.

The features change even when the number does not, and this is the part that recurs most. Where the selection
step could be measured, the set chosen inside a fold overlapped the set chosen on all samples at a Jaccard
index as low as 0.12, and in one paper after another a small or unresolvable difference in accuracy sat beside
a selection that did not survive at all — Jaccard 0.39, 0.69 and 0.12 in three papers whose differences in
accuracy were 19.6, 0.2 and 2.5 points. The sharpest case reproduces its published numbers to the digit under
the authors' own code, and refitting its selector on the same samples with only a different random seed
returns its 1,075-protein signature at a Jaccard of 0.144, against about 0.075 for 1,075 proteins drawn at
random. **A signature
chosen with the test labels in hand is not a finding about biology even when the accuracy it supports barely
moves.** For a paper whose product is a gene list rather than a classifier, that is the whole of the matter,
and the delta is the least informative thing the audit can report about it.

And the correct order is not a trade-off. It is the same analysis with each fitted step fitted where it
belongs; it costs implementation care and, for a nested search, computation, but it does not cost
performance — in several papers here the corrected estimate was the higher one. A practice that happens to be
harmless on one dataset is not thereby a sound practice, and an estimate obtained the right way needs no
argument about how much it would have differed.

The take-home message is therefore the plain one: fit every step that learns from data inside the training
part of each fold, and say in the Methods where it was fitted. What this audit adds is not permission to skip
that, but a measurement of what is at stake when it is skipped. What is at stake is sometimes the number,
sometimes the conclusion, and most often of all the list of features the paper is actually about.

### Limitations

The set of papers rebuilt here was determined by what could be downloaded, loaded and matched to labels, and no
rate of leakage in the literature can be estimated from it. The screen finds papers that say what they did and
misses papers that do not. Where a paper's text and code disagreed, we report both rather than choosing. Several
analyses could not be rebuilt at all, for reasons recorded individually in Supplementary Table S9. Our reading of
the prior literature was assembled by hand after an automated search that missed most of the closest work, which
is itself a caution about screen-based claims of novelty.

## Methods

### Finding candidate papers

Europe PMC was searched on 2026-12-30 with twelve queries over the whole open full text, not only titles and
abstracts, each split into six publication periods (up to 2009, 2010-2014, 2015-2019, 2020-2022, 2023-2024,
2025-2026) so that older work was not crowded out by recent work. The queries pair wording that places a step
before the evaluation split ("before cross-validation", "prior to splitting", "on the entire dataset") with the
name of a step that learns from data: feature or variable selection, differential expression, univariate screening,
standardisation, normalisation, imputation, batch correction, principal component analysis, independent component
analysis, matrix and tensor factorisation, autoencoders, and synthetic over-sampling. Two further queries catch
papers that describe a fixed feature set carried into cross-validation without saying when it was fixed. Every
query, its period, the time of retrieval, the number of hits and the number of records actually retrieved are in
Supplementary Table S1; where a period returned more records than the retrieval cap, the shortfall is listed there,
and those records are missing from the screen. Records were merged on digital object identifier, PubMed identifier,
PubMed Central identifier and normalised title. Reviews, editorials, letters, comments, errata and retractions were
removed by publication type.

### Deciding which papers to read

Full text was fetched for every record in PubMed Central that survived the type filter. Each document was split
into sentences, keeping the title of the section each sentence came from, and a sentence was kept when it named a
step that learns from data and either placed it before the evaluation split or applied it to the whole dataset,
cohort or sample. Papers were then separated into those that contain such a step and those whose subject is
leakage itself; the latter are prior work, not audit material, and are listed separately. The screen is a way of
ordering reading, not a measurement: papers that use the whole data without saying so are not found by it, and the
set that reaches the audit is therefore not a sample from which a rate of leakage in the literature could be
estimated.

### Reading a paper

For every paper that was read in full, the sentences that fix the order of operations were recorded verbatim with
their section titles, and each path by which information from held-out samples reaches a fitted step was classified:
supervised feature selection (L1), unsupervised preprocessing such as standardisation, imputation or batch
correction (L2), representation learning such as principal component analysis, matrix or tensor factorisation or an
autoencoder (L3), selection of components by their relation to the outcome (L4), resampling such as synthetic
over-sampling (L5), and selection of features, ranks, models or hyperparameters using the same cross-validation that
is reported as the result (L6). The strength of the evidence was recorded separately: stated in the text with the
cross-validation it refers to (E1), fixed unambiguously by the text, an equation or a figure (E2), ambiguous in the
text but settled by released code (E3), suspected but not established (E4), correct handling confirmed (E5), or a
different evaluation aim, so outside the scope (E6). Papers whose order of operations is settled only by released code, with the text silent or ambiguous, carry evidence level E3 and are reported both in the ledger and as one of the pre-specified sensitivity subsets, where the primary comparison is recomputed with them removed; they are not given a separate column in every table.

A step that uses nothing beyond the sample it transforms is not a path: scaling each sample to its own mean and
variance, logarithms, fixed external references, projections used only for a figure, and selection carried out
inside a training set. Where a paper's text and its released code disagree, both are reported and the paper is held
until the version that produced the published numbers can be identified.

### Rebuilding a benchmark

Each audited paper was rebuilt from its own data with its own model, cross-validation scheme, hyperparameters,
search budget and metric. Five conditions were compared. P is the value printed in the paper. A0 reproduces the
authors' analysis as closely as their code, environment and split allow, including, where they did so, evaluation
on synthetic samples. A keeps the authors' order of operations but uses the outer folds, seeds and evaluation
samples shared with the corrected run. B fits every step that learns from data inside the training part of each
outer fold and applies the fixed result to the held-out samples; where the paper chooses a feature count, a rank, a
model or a hyperparameter, B makes that choice by an inner cross-validation within each outer training set, and
where the paper fixed them, no inner loop was added. Conditions of the form C correct one step and leave the rest as
published; conditions of the form K leave one step as published and correct the rest, which together separate the
contribution of each step from their joint effect. Simple baselines were added where a paper's claim rests on a
comparison. The difference of interest is A minus B; the difference between the printed value and the corrected run
mixes it with everything that failed to reproduce, and is never reported as the effect of the correction.

For a decomposition, placing a held-out sample in a space built from the training samples is part of the method and
is stated explicitly: for principal components, the centring, scaling and directions estimated on the training rows
are applied unchanged; for non-negative factorisation, the basis is held fixed and the coordinates of a new sample
are found by non-negative least squares; for canonical polyadic and Tucker decompositions, the factors of the modes
other than the sample mode, and the core, are held fixed and the sample's coordinates are found by least squares on
the sample-mode unfolding. Each implementation was checked by confirming that it returns the training samples'
own coordinates when applied to the training data. Where no such extension exists, because the construction of the
input itself needs the held-out label, the paper is reported as a structural case rather than forced into a
substitute analysis.

### What was measured

Each paper's own metric decides its result. Classification was summarised by accuracy, balanced accuracy, the area
under the ROC curve, average precision, F1, Matthews correlation, sensitivity, specificity, log loss and the Brier
score; regression by root mean squared error, mean absolute error, the coefficient of determination and rank and
product-moment correlation; survival by Harrell's concordance. Areas under curves were computed from the pooled
held-out predictions of all folds rather than averaged over folds, which for leave-one-out is the only definition
available. Differences are reported so that a positive value means the corrected run performed worse: for a metric
where larger is better, A minus B, and for an error, B minus A. Metrics are never averaged across families; a
difference in the area under a ROC curve and a difference in a root mean squared error are reported separately,
and only the counts of papers whose result dropped, held or improved are pooled, using a band of two percentage
points, with one and five points as sensitivity analyses. One comparison represents each paper, chosen by a rule
fixed before the results were seen: the task and metric the paper's abstract reports first for the model it
proposes or singles out. Intervals around a paper's own difference come from a paired bootstrap over its samples,
resampling the same samples for both conditions; intervals across papers come from a bootstrap over papers,
repeated with papers that share a public dataset resampled as one cluster.

## Data and code availability

Every accession, retrieval time and checksum is recorded in Supplementary Table S3. The analysis code, the study
ledger, the aggregated tables and the per-sample held-out predictions for every condition accompany this report.
No data were obtained under restricted access, and no authors were contacted.

# References

::: {#refs}
:::
