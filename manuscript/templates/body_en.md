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
open full text of {{n_search}} papers, read {{n_fulltext}} of them by machine, triaged {{n_triaged}} by hand and
rebuilt {{n_reanalysed}} benchmarks from their own deposited data, comparing the authors' order of operations with
an otherwise identical analysis in which every fitted step is confined to the training part of each outer fold.
The two runs share samples, folds, seeds, algorithms, hyperparameter grids, search budgets and metrics, so the
only thing that differs between them is which samples each fitted step saw, and — for a paper that chose a
feature count, a rank or a model on the folds it reported — where that choice was made. A paper whose two runs
cannot be scored on the same samples is reported on its own and kept out of every pooled statistic. Single-step conditions separate the contribution of each step. Across the papers rebuilt so far the correction moves the headline accuracy-type result by a median
of {{accuracy_median}} points (interquartile range {{accuracy_q1}} to {{accuracy_q3}}) and the area under the ROC
curve by a median of {{auroc_median}} points ({{auroc_q1}} to {{auroc_q3}}), with the largest change in either family {{auroc_max_drop}} points. Papers whose own metric has a different scale are not covered by either median: the largest such difference is a published {{big_metric}} of {{big_a}} for a {{big_field}} classifier falling to {{big_b}}, which is close to the value that paper's own external test set had already reported. Of the {{n_in_summary}} papers whose two
runs are scored on the same samples,
{{share_unchanged_002}}% move by less than two points, {{share_dropped_002}}% fall by more and
{{share_improved_002}}% improve by more. Only {{rank_papers}} papers so far put several methods on one
dataset and metric; across them {{rank_pairs_reversed}} of {{rank_pairs}} method pairs change order and the best
method changes for {{rank_winner_changes}}, but {{rank_dominant_pairs}} of those pairs come from a single paper,
so this is an observation and not yet an estimate. The effect is therefore neither universal nor negligible, and its size is a
property of the individual analysis rather than of the leakage path alone — which is the reason it cannot be
anticipated, and why the finding that most numbers moved little is not an argument for leaving the steps
outside the folds. What moves is more often a conclusion than a number. This is an interim report: the audit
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
[@mirghayed2026]. Its corrected pooled out-of-fold area under the ROC curve is 0.987, which is a reminder that
removing leakage does not always lower a number much. That is what we do here, across papers rather than within
one. The contribution is the design — reproduce first, then correct one step at a time, on
each paper's own data with its own metric — rather than the number of papers, and nothing in this report should
be read as the first demonstration that the mechanism exists.

## Results

### What the search found and what could be rebuilt

Twelve full-text queries over six publication periods returned {{n_hits}} records, {{n_search}} after merging on
identifier and normalised title and removing reviews, editorials, letters, comments, errata and retractions. Full
text was retrieved for {{n_fulltext}} of them. A sentence-level screen for a fitted step placed before, or applied
across, the evaluation split flagged {{n_screened_flagged}} papers for reading. Of the {{n_triaged}} read in full
so far, {{n_eligible}} were eligible, {{n_excluded}} were excluded and {{n_uncertain}} could not be decided. Access was not the main obstacle. The
largest single group, {{reason_other}} papers, were method, tool or benchmark papers rather than applied
analyses; {{reason_no_cv_metric}} reported no out-of-sample estimate at all, because every performance figure
was computed on the same samples used to select the features, leaving nothing to correct;
{{reason_leak_absent}} turned out to handle the step correctly. Access accounted for {{reason_data_request}}
papers whose data require an application we did not make and {{reason_data_nonpublic}} with no public data at
all. The full breakdown is in Supplementary Table S9.

<!-- FIGURE 1 -->

The study ledger holds {{n_ledger}} papers with their evidence recorded — the eligible papers from the triage
together with the seed candidates and the special cases carried from the start of the project — and
{{n_reanalysed}} of them have been rebuilt and evaluated end to end, across {{n_fields_rebuilt}} fields. Of
those, {{fidelity_f1}} were rebuilt from the authors' own code and data, {{fidelity_f2}} reimplemented from the
text on the authors' data, and {{fidelity_f3}} reimplemented with an assumption about a setting the paper does
not state. The fidelity code records how a paper was rebuilt, not how closely its number was matched; the
published value beside the reproduced one is in Supplementary Table S5. {{n_held_out}} rebuilt papers are kept
out of every pooled statistic because their two runs cannot be scored on the same samples, and the reason is
recorded for each in Supplementary Table S4. Availability decided which papers reached this stage, and the
set is therefore purposive: it supports statements about how much the numbers move in the analyses we could
rebuild, and not an estimate of how common leakage is in the literature.

### How far the headline numbers move

<!-- FIGURE 2 -->

Figure 2 shows every rebuilt paper as a pair: the value under the authors' order of operations and the value when
the same analysis confines each fitted step to the training folds. Differences are reported so that a positive
value means the corrected run performed worse, and metric families are never pooled. For a metric bounded in
zero to one the difference is given in points of that metric; for an unbounded error, where a point has no
fixed meaning, it is given as a percentage of the error itself. The share of papers that moved by more than a
given band is a count of papers, each judged on its own family's scale, and not an average across families. For accuracy-type metrics the
median difference is {{accuracy_median}} points over {{accuracy_n}} papers (interquartile range {{accuracy_q1}} to
{{accuracy_q3}}, largest {{accuracy_max_drop}}); for the area under the ROC curve it is {{auroc_median}} points
over {{auroc_n}} papers ({{auroc_q1}} to {{auroc_q3}}, largest {{auroc_max_drop}}).

Pooling only the direction of the change, over the {{n_primary}} papers with a representative comparison,
{{share_dropped_002}}% fell by more than two points, {{share_unchanged_002}}% stayed within two points and
{{share_improved_002}}% improved by more than two points.
Widening the band to five points leaves {{share_dropped_005}}% dropped and {{share_unchanged_005}}% unchanged;
narrowing it to one point leaves {{share_dropped_001}}% dropped and {{share_unchanged_001}}% unchanged. The
distribution is strongly right-skewed: most corrections change little, and a minority change a great deal.

### Which step is responsible

<!-- FIGURE 3 -->

{{ablation_instances}} single-step conditions, covering {{ablation_steps}} named steps that fall into
{{ablation_families}} families, separate the contribution of each fitted step from their joint effect
(Figure 3). Steps are grouped by what they are allowed to see. Taking each paper at its own primary dataset and
metric, the largest single-step effect comes from {{step_top_family}} ({{step_top_max}} points, over
{{step_top_papers}} papers), followed by {{step_second_family}} ({{step_second_max}} points). The split that holds over the most papers is whether the
step is allowed to see the labels. Steps fitted on the inputs alone — scaling, normalisation, filtering,
harmonisation, imputation, decomposition — have a median effect of {{sees_inputs_median}} points over
{{sees_inputs_papers}} papers: in the typical analysis they cost nothing at all. Steps that use the labels —
feature selection, and the choice of a threshold, a feature count or a model on the reported folds — have a
median of {{sees_labels_median}} over {{sees_labels_papers}} papers, and synthetic resampling a median of
{{sees_resampling_median}} over {{sees_resampling_papers}}. The medians are not the whole story and should not
be read as a licence either: the largest single inputs-only effect we have measured is
{{sees_inputs_max}} points, from harmonisation in a cohort where the batches themselves carried the outcome.
The rule a median supports is about the typical case, not about the case in hand. The comparison between families still rests on a handful of papers
each, as Figure 3d shows, and should be read as a description of what has been measured rather than as an
estimate. Where several paths coexist their effects are not additive, so the single-step conditions are
reported alongside the joint difference and never summed.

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
rows contain **453 distinct predictor patterns and 466 distinct records**: with eighteen non-constant binary
symptoms the table cannot hold more, and each row appears about twelve times. A held-out row is therefore
almost always an exact copy of a training row, and the reported 98 per cent is what a model scores for having
memorised 453 patterns. The three leaking steps in that paper are, correspondingly, worth nothing at all. We
verified the counts ourselves from the prepared matrix rather than taking them from the text.

These are not findings about data leakage, and we do not count them as such anywhere in the aggregates. They
belong here because they bear on how the aggregates should be read. A reader who takes the median correction
in this paper as the size of the problem with a published number is reading only the part of the problem this
design was built to measure.

### What the authors said about their own leaks

A number of these papers name a leakage path themselves, in a limitations paragraph or a methods sentence, and
the audit can ask whether the step they named is the step that mattered. In {{named_papers}} papers where a
named step and an unnamed step were both measured separately, **the named step was worth at most
{{named_said_max}} points and the unnamed step as much as {{named_other_max}}**. One paper's limitations
apologise for computing a feature ranking on every row; correcting it alone changes nothing, and the whole of
the effect is a feature-count sweep reported on the same folds, which the paper does not mention. Another
worries about quantile-normalising all its arrays together; that is worth exactly zero, and the effect is the
p-value cutoff chosen on the full cohort. A third states verbatim that it min-max normalised the training and
test sets jointly; that path is worth {{named_said_max}} points, while the surrogate variable analysis it does
not flag is worth {{design_big_step}}.

The opposite case also occurs, and it is instructive. One paper's abstract advertises leak-free
cross-validation while its body lists four fitted steps outside the folds, calls them "an acknowledged,
partially unquantified source of optimistic bias", and bounds them on a single fold at 1.9 points of
F1. Repeating that over five folds and three seeds gives {{design_small_bound}} points: the authors' own bound
was accurate. What distinguishes this case from the three above is not candour — all four are candid — but
that these authors measured rather than reasoned.

The practical consequence runs the other way from reassurance. If the step an expert author identifies as the
worry is routinely not the step that carries the effect, then no reader, referee or author can rank leakage
paths by inspection, and the ranking in this paper's own per-step analysis is an average over papers, not a
rule for the next one. The procedure that does work is the one that does not require the ranking to be known:
fit every step inside the fold.

### A correction that is told the answer

Two of the papers rebuilt here share a mechanism that the usual framing of this problem does not cover. In
both, a batch correction was fitted across every sample — the ordinary leak — but it was also handed the
outcome as a covariate of its own design matrix, so the correction was told, for every sample including the
held-out ones, which class it belonged to. In the first, surrogate variable analysis was run over all samples
with a design of the class labels; the published accuracy is 1.00, the faithful reproduction
{{design_big_a}}, and confining the fitted steps to the training folds gives {{design_big_b}}, a difference
of {{design_big_delta}} points. That single step accounts for {{design_big_step}} points of it, and leaving it
leaking while correcting everything else still returns {{design_big_k}}: the published result is this one path
almost alone. In the second, the batch correction was given the subtypes; the published error is zero, the
reproduction reproduces it, and correcting that step alone gives {{design_small_step}} points of error out of
the {{design_small_delta}} total.

The second paper separates the two mechanisms, because its correction can also be run across all samples
*without* the labels. Done that way it gives a worse result than fitting inside the fold, not a better one. So
what inflated the published number was not the scope of the fit but the design: a correction that is told the
answer will remove the variation that does not agree with it. This matters practically because neither
analysis wrote the design matrix itself. Both called a published convenience wrapper whose documented
interface takes the class labels as an ordinary argument, and in both the leak is one keyword deep.

### What the simulations confirm

The real-data comparison cannot say what would have happened had there been no signal at all, so a grid of
{{sim_cells}} synthetic settings was run at {{sim_reps}} repetitions each, varying the sample size, the number
of features, the class balance, the correlation between features and the number of features kept. In the
settings built with **no informative feature whatever**, selecting features on all samples and then
cross-validating the model alone reaches an area under the ROC curve of {{sim_null_a}} at
{{sim_null_n}} samples and {{sim_null_p}} features — a perfect classifier of noise — while the same pipeline
with the selection inside each fold returns {{sim_null_b}}. Across every null setting the corrected arm stays
between {{sim_null_lo}} and {{sim_null_hi}}: it reports chance, which is the correct answer, and this is the
negative control the design requires.

Two things in that grid match what the rebuilt papers show. Fitting a principal-component decomposition on all
samples manufactures nothing when there is nothing to find ({{sim_null_pca}} on the null settings), which is
the simulated counterpart of inputs-only steps costing close to zero in the real analyses. And where a real
signal is present the ordering of the steps is the same as in the papers: supervised selection
{{sim_real_sel}}, synthetic over-sampling {{sim_real_smote}}, decomposition {{sim_real_pca}}, standardisation
{{sim_real_scale}}. Supplementary Figure S1 gives the full grid. The simulation is a check on the machinery and
on the direction of each mechanism; the size of the effect in any real dataset is not read off it.

### Whether the same features are chosen

A paper's number can survive the correction while the features it names do not. Where the rebuilt analysis has
a selection step and we could measure both, the set chosen inside a fold overlaps the set chosen on all samples
at a Jaccard index between {{stab_lo}} and {{stab_hi}} (median {{stab_median}} over {{stab_n}} papers); every
value and the sentence of the study record it came from are in `results/tables/selection_stability.tsv`. The
two ends of that range are instructive. At the stable end a filter whose ranking barely depends on which rows
it sees reproduces almost the same list in every fold, and the correction costs nothing. At the unstable end a
selector returns a list that overlaps the published one little more than two random subsets of the same size
would, in which case neither the leaky nor the corrected list is a finding. Stability and performance move
independently: the paper with the largest performance difference is not the one with the least stable
selection.

### What the size of the change travels with

<!-- FIGURE 4 -->

Figure 4 relates each paper's difference to the number of samples, the number of features per sample, the
fraction of features kept by the selection step, and the number of coexisting leakage paths. The analysis plan, fixed before any paper was rebuilt and deposited with this report, requires
at least ten papers before an association is estimated at all; panels that clear it carry a rank correlation and
panels that do not state the count instead. The panel for the fraction of features kept by the selection step
carries only the papers whose own results file records that count unambiguously, which is well short of the
floor; a count inferred from the size of a paper's input matrix would not be the same quantity, so it is left
out rather than estimated. At this size every one of these estimates is provisional, and none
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
{{split_random_delta}} ({{split_random_lo}} to {{split_random_hi}}) — nothing. Under folds that hold out whole
states, so that no county is predicted from its own neighbours, the same correction costs
{{split_spatial_delta}} ({{split_spatial_lo}} to {{split_spatial_hi}}), about {{split_ratio}} times as much and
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

<!-- FIGURE 5 -->

<!-- FIGURE 6 -->

Rankings appear to move more than the headline numbers do, on a base too small to measure. Only
{{rank_papers}} of the rebuilt papers compare several methods on one dataset and metric. Taking each of them at
its own primary metric, {{rank_pairs_reversed}} of {{rank_pairs}} method pairs swap order when the leakage is
corrected and the best method changes for {{rank_winner_changes}} of the {{rank_papers}}; {{rank_dominant_pairs}} of those
pairs come from {{rank_dominant}} alone, which is also the paper whose winner changes. The observation worth
recording is the mechanism rather than the rate: a method can lose its place in a benchmark while the published
accuracy of every method in it moves very little, because what the correction removes is shared across methods
unevenly. Every metric of every such paper is in Supplementary Table S8. Figure 5a and 5b show where each method lands and what happens to the margin at the
top. The verdict on each paper's own stated conclusion is adjudicated separately, by criteria fixed before the
results were seen and applied in the order the plan sets. {{verdict_recorded}} of the {{verdict_checked}} papers
with a representative comparison have been adjudicated so far: {{verdict_breakdown}}, with Figure 5d showing
the distribution. Reapplying the rule mechanically to the aggregated tables now contradicts
{{verdict_contradictions}} of those verdicts; when it was first run it contradicted one, where a paper whose
reproduction had failed had been recorded as Maintained because the difference between its arms was inside the
no-change band. The plan applies the clause on an unreproduced baseline first, so that verdict is now
Inconclusive and the band finding is kept as a note. One further verdict is flagged rather than contradicted,
because it rests on the clause about the width of the paired interval, which the aggregated tables do not carry
and which the rule applies before the clause on reversal; that paper's own record gives the interval. The remaining papers are not yet adjudicated, and a Maintained verdict
concerns predictive performance alone, not the whole of a paper's biological finding. Figure 6 shows the full ladder of conditions for representative papers, one per kind of leaking step
together with the largest and the smallest change observed.

Two reversals are worth stating in full, because they show the two different ways a conclusion can fail. In a
paediatric brain-tumour survival study, the claim is that a gene-expression signature improves on a clinical
baseline. The gene screen is run on the whole cohort, which the authors disclose. In their order the signature
reaches a concordance index of {{rev_a}} against the baseline's {{rev_d}}, an advantage of {{rev_ad}}
({{rev_ad_lo}} to {{rev_ad_hi}}); with the screen confined to each training fold it reaches {{rev_b}}, which is
{{rev_bd}} ({{rev_bd_lo}} to {{rev_bd_hi}}) against the same baseline — nominally worse, with an interval
covering zero, and the integrated Brier score agrees. The whole of the claimed advantage over routine clinical
variables is the screen. In a multi-omics benchmarking study the failure is of a different kind: the authors
exclude one cohort after seeing its results, saying so themselves and calling it a delicate thing to do.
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
{{agg_mean}} by that statistic and {{agg_pooled}} when the same samples are pooled into one curve: a gap of
{{agg_gap}} points, produced by the choice of how to aggregate and larger than either of the two leaks we then
measured in it. An audit of fit scope alone would have passed over it.

Three consequences follow for practice. First, the order of operations belongs in the Methods section as
explicitly as the model and the metric: a large part of the ambiguity we met was not disagreement about what is
correct but silence about what was done. Second, supervised selection does carry the largest single-step effect we have measured, which is what the
methodological literature would predict — but it is not alone: synthetic over-sampling and batch correction
each reach a comparable size in some paper, while scaling and normalisation cost almost nothing anywhere. The
comparison between families rests on a handful of papers each and is not established, but it is already enough
to say that confining only the selection step cannot be assumed sufficient. Third, a performance drop is a statement about an estimate, not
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

Conclusions move further than numbers. In the papers rebuilt here the headline accuracy often survived while
the claim built on it did not: a signature's advantage over routine clinical variables disappeared, the
statistical support for a benchmark winner evaporated, a method lost its place in a ranking. A reader who
checks only whether the reported accuracy would have changed is checking the quantity that moves least.

The features change even when the number does not. Where the selection step could be measured, the set chosen
inside a fold overlapped the set chosen on all samples at a Jaccard index as low as 0.12. A paper whose
accuracy is unaffected may still be naming different biomarkers, and in at least one case neither list was
distinguishable from a random subset of the same size.

And the correct order is not a trade-off. It is the same analysis with each fitted step fitted where it
belongs; it costs implementation care and, for a nested search, computation, but it does not cost
performance — in several papers here the corrected estimate was the higher one. A practice that happens to be
harmless on one dataset is not thereby a sound practice, and an estimate obtained the right way needs no
argument about how much it would have differed.

The take-home message is therefore the plain one: fit every step that learns from data inside the training
part of each fold, and say in the Methods where it was fitted. What this audit adds is not permission to skip
that, but a measurement of what is at stake when it is skipped, and the finding that what is at stake is
usually a conclusion rather than a number.

### Limitations

The set of papers rebuilt here was determined by what could be downloaded, loaded and matched to labels, and no
rate of leakage in the literature can be estimated from it. The screen finds papers that say what they did and
misses papers that do not. Where a paper's text and code disagreed, we report both rather than choosing. Several
analyses could not be rebuilt at all, for reasons recorded individually in Supplementary Table S9. Our reading of
the prior literature was assembled by hand after an automated search that missed most of the closest work, which
is itself a caution about screen-based claims of novelty.

## Methods

<!-- methods_draft.md is inserted here by the build -->

## Data and code availability

Every accession, retrieval time and checksum is recorded in Supplementary Table S3. The analysis code, the study
ledger, the aggregated tables and the per-sample held-out predictions for every condition accompany this report.
No data were obtained under restricted access, and no authors were contacted.
