# 解析計画の変更記録

（なし。v1.0 は 2026-12-30 に固定）

## 2026-12-31 — framing after the prior-work review (no change to the analysis plan)

`docs/prior_work.md` establishes that the mechanism, the prevalence and the possibility of ranking
reversals are all already published, and that two studies measure the preprocessing effect at a larger
scale than this project: García-Hidalgo et al. (2026) over 50 radiomics datasets with an explicit
global-versus-nested comparison, and Asiaee et al. (2026, not peer reviewed) over 32 drug-response
methods by code inspection without re-measuring performance. The claim of this manuscript is therefore the
design and not the size: each paper's own reported value is reproduced first, so that failure to
reproduce is separated from the effect of the correction; the correction is decomposed step by step with
an interaction term; unsupervised decompositions are corrected with stated out-of-sample extensions; and
the verdict on each paper's conclusion follows a rule fixed before the results were seen. Nothing in the
conditions, the metrics or the selection rules changes. The word "first" is not to be used of the
mechanism, the taxonomy or the prevalence.

Also recorded as a limitation: the automatic screen's list of papers that study leakage rather than
contain it (`literature/prior_work_candidates.tsv`) missed most of the closest prior work, which was found
by citation following instead.

## 2026-12-31 — P0172 and P0503: budget and scope deviations recorded by the study agent

Results seen at the time of writing: none of the conditions below had finished; only the published values,
the released code and the availability probes were known. The deviations are as fixed then; where a budget was
later recovered, the correction is noted inline and marked **[revised after the runs]**.

**P0172 (10.3390/brainsci16020181).** No condition was run. The input to the step under test — the
per-subject spatially constrained ICA feature vector before ComBat — is not published, and the released
scripts read matrices whose variable is already `combat_result`. Regenerating it needs DPARSFA and the GIFT
toolbox in MATLAB, neither of which is installed. Reason code `RAW_MISSING`, with `ENV_FAIL` and `COMPUTE`
secondary. Raw ABIDE I and II imaging is openly downloadable, so this is not `DATA_NONPUBLIC`. The leak
classification is kept and reported with quotations; the performance comparison is not.
**[revised after the runs]** In place of a condition, `run.py` measures what the released order of operations
does to synthetic data of the paper's shape that contains no class signal at all. The result revised the
weighting between the two recorded paths, though not the classification: the global supervised projection
(LDA fitted on all rows with all labels, then a scaler, then a one-component PCA) manufactures 0.55 accuracy
at 28 features and 0.717 at 3500 against 0.44–0.50 for the same pipeline fitted in-fold, while ComBat with the
diagnosis in the design does not inflate accuracy at all here (0.49 at 28 features, 0.30 — below chance — at
3500). The reported 83.23% is therefore attributed to the projection rather than to the harmonisation. This is
not a condition of the plan and no real sample enters it.

**P0503 (10.1177/25424823261449503).** Three deviations from §6 of the plan, all forced by the shared
workstation (load average 120–230 on 32 cores from other studies running concurrently; a single XGBoost fit
with the paper's hyperparameters took 81 s against a nominal few seconds):

1. The hyperparameter-selection path (L6) is measured with a 12-candidate search instead of the paper's 40,
   with a 3-fold inner cross-validation and 5 outer repetitions. The budget is identical in both arms, which
   is what §8 of the instructions requires of an A-versus-B pair; it is smaller than the paper's, which is
   reproduced only in condition A0.
2. The fully nested condition — feature selection *and* hyperparameter search both inside every outer
   training fold — was not run. Its cost is the product of the two (about 40 × 5 × 5 recursive eliminations
   per seed), several hundred CPU-hours here. The two paths are therefore reported separately: A versus B for
   the selection path at the published hyperparameters, and A_tune versus C_tuning for the tuning path.
   Reason code `COMPUTE` for the missing joint condition.
3. The spatial-dependence conditions (A_state, B_state, folds grouped by state) use 5 repetitions.

The main A-versus-B comparison keeps the 20 repetitions of §6. **[revised after the runs]** It did: the
A/B/D group completed all 20 repetitions. Only the tuning group (A_tune, C_tuning) and the spatial group
(A_state, B_state) are at 5, so deviations 1 and 3 stand and the primary Delta is at full strength. Going
from 5 repetitions to 20 moved the primary Delta from +0.0053 to +0.0058 RMSE and the interval from
(−0.0073, +0.0290) to (−0.0059, +0.0250); the conclusion, no change, is the same at both budgets.

A fourth deviation, decided before any condition result was seen and recorded here for completeness: no
`C_impute`/`K_impute` condition was run for the median-imputation step. The public EPA input has no missing
and no non-finite cells — the EQI readme states it and `prepare.py` asserts it — so the imputer is the
identity map and those two conditions are arithmetically identical to A and B. The L2 path's contribution is
zero by construction, not by measurement, and is reported as such.

## 2026-12-31 — S001, S002, S003: three adjudication cases, recorded by the study agent

Results seen at the time of writing: for S002, the structural TLE-HS-versus-HC conditions of a first run on the
paper's own unfiltered cohort (A accuracy 0.661, B 0.703, no-harmonisation baseline 0.773); for S001 and S003
no conditions exist to have seen. Nothing in the conditions, the metrics or the selection rules changes.

**S001 (10.3390/genes11121493).** No condition was run and none is definable. The tensor's modes *are* the
outcome: the sixteen classes are the pairs (multiomics measurement group, tissue), and the tissue is mode k of
x(i,j,k,m) in R^(123817 x 24 x 2 x 3), so the discriminant feature u(1,j) u(2,k) u(1,m) of a held-out sample
needs that sample's own tissue index k* and measurement-group index j* — that is, its label. There is no sample
mode along which one sample can be removed and projected back; a "sample" is a cell of a 24 x 2 x 3 index grid.
Reason code `NO_OOS_EXTENSION`, with `CODE_MISSING` secondary, conclusion `Not_assessable` by §9. The 49 GB
GSE130408 archive was deliberately not downloaded: an A0 reproduction with no definable B to compare it against
would not answer the question. The finding is checked instead against the paper's own Tables 2, 7 and 8 and
against the algebra of a two-level tensor mode (`studies/S001/structure_check.py`).

**S002 (10.1016/j.nicl.2021.102765).** Conditions A, B, K_scale, K_both and D were run. Five deviations:

1. The C grid is the nine values of the released `SVCModel.py`, not the thirty-nine of §2.6.3, to keep one
   condition inside the hour. The grid is identical in every condition.
2. The chosen C is refitted on the whole 80% split, where §2.7 step 3 keeps the best of the ten fold-pipelines.
3. Twenty repetitions, not the paper's one thousand (§6 of the plan).
4. The released cohort filter of `enigma_data.partition` (keep only label-by-site groups of more than nine; the
   paper does not mention it) is applied to the lateralisation and diffusion tasks, where without it a site
   contributes a single participant or misses the training split altogether and parametric ComBat has nothing to
   estimate. The primary structural task is reported both without the filter — the paper's own 336 + 336 — and
   with it, as separate dataset rows. The filter was chosen on the site-coverage diagnostic that
   `results.json:site_coverage` records (smallest site in the cohort, smallest site in the training split, sites
   absent from the training split), never on any accuracy; on the primary task, where it is not needed, it moves
   the Delta by 0.4 pp.
5. `ComBatSite.fit` in `studies/S002/pipeline.py` substitutes the unshrunk gamma and delta for a batch holding a
   single row, where `rba4.steps.ComBat` divides by zero and returns NaN (the within-batch variance estimate is
   then the constant 1 for every feature, so its variance across features is zero and the empirical-Bayes prior
   parameters blow up). That is a latent bug in the shared library; it was left for the coordinator rather than
   patched here, because other studies were running against `scripts/rba4/` at the time.

The attribution question the paper poses — whether the published numbers came from the whole-cohort ComBat its
text describes three times, or the in-fold ComBat its released pipeline implements — is recorded as **not
established** (`LEAK_UNCERTAIN`, `leakage.attribution.held: true`): the only released snapshot was pushed
2020-11-19, two months before the article was submitted and eight before the accepted revision, and it
contradicts the text in four further checkable respects. The A/B pair is still run, because the input matrices
are public and both candidate fit scopes are well defined. The measured levels are not treated as evidence
about which version ran.

**S003 (10.1016/j.celrep.2021.108927).** No condition was run, by step 2 of the brief: the scaling and the HOSVD
are refitted on the sub-tensor that excludes the held-out patient, and that patient enters by a genuine
out-of-sample projection onto the training location vectors. Reason code `LEAK_ABSENT`, evidence level `E5`,
conclusion `Maintained`. Two sentences of the paper would, read literally, describe a representation-learning
leak that the released code does not contain; both are recorded under `leakage.text_code_discrepancies`.

## 2026-12-31 — N0208, N0209, N0239, N0265: deviations recorded by the study agent for the four unsupervised-step papers

Results seen at the time of writing: N0239's A0 (0.9906) and N0265's availability probe. The N0208 and
N0209 conditions had not finished; the deviations below were fixed before their results were known, and
nothing was tuned towards a published value.

**N0208 (10.1007/s12672-026-04505-3).** Four deviations, all forced by the design the paper uses.
1. The authors' own split — fit on GSE32863, validate on seven other series — **cannot carry condition B**:
   ComBat has no out-of-sample extension for a batch that was absent when it was fitted, so holding a whole
   series out leaves its batch parameters undefined. A, B and the per-step conditions therefore run on a
   pooled stratified 10-fold cross-validation over the merged 866-sample cohort, in which every series
   appears on both sides of every fold, and the authors' split is reported separately as A0. The published
   value is compared against A0, the Delta against the pooled design.
2. The paper does not list which 113 of the combinations of its 12 named base algorithms were run, nor the
   number of core genes the selector keeps. The audit uses a documented 3 x 4 = 12-pair reconstruction
   (selector in {RF, LASSO, Ridge}, classifier in {RF, Naive Bayes, SVM, LDA}, all six among the paper's
   twelve) and fixes k = 4 core genes from the paper's own reported result. The reconstruction contains the
   paper's winning pair. The L6 condition therefore measures the effect of selecting among 12 candidates on
   the reported evaluation, not among 113: it is a lower bound on the paper's own selection effect.
   METHOD_UNDERSPECIFIED is recorded for that detail.
3. Five repetitions, not twenty (plan section 6: one repetition of condition B exceeds ten minutes).
4. The limma differential-expression step is fitted on the fold's GSE32863 training rows in **every**
   condition, because in the paper's own design GSE32863 is the training set and the paper says so ("Based
   on the DEGs identified from the training set (GSE32863)"). It is not one of the leaking paths and is held
   fixed so that the two conditions isolate exactly the harmonisation and the model choice.
   Cohort note: the reconstruction finds 27 tumour/normal pairs in GSE7670 where Table 1 states 26 and does
   not say which pair was dropped, giving 866 samples against the paper's 864; and GSE30219's "293 LUAD" in
   Table 1 is in fact every tumour histology in that series (85 ADC, 61 SQC, 56 LCNE, 39 BAS, 24 CARCI,
   21 SCC, 4 other, 3 LCC). The paper's grouping is reproduced faithfully rather than corrected, because the
   audit measures that paper's pipeline; both facts are recorded in `studies/N0208/notes.md`.

**N0209 (10.1016/j.isci.2023.108042).** Four deviations.
1. The 943-sample cohort is reconstructed from Table S2A and the deposited GEO fields; eight of the nine
   batches reconcile exactly and GSE72326 comes out two SLE samples short (32 against 34) under the paper's
   own nephritis-exclusion rule, so the audit runs 941 samples (763 SLE, 178 CTL). The merge yields 12,726
   shared gene symbols against the paper's 13,111 and 186 of the published 189 feature genes.
2. The authors' own 70/30 split is not identifiable, so condition A — the paper's order of operations over
   twenty repeated stratified 70/30 splits — stands in for A0 when the published value is compared.
3. The classification-threshold search of STAR Methods is not reproduced; the primary metric is AUC, which
   is threshold free, but the paper's accuracy, sensitivity and specificity are therefore not directly
   comparable to the audit's.
4. A second L2 path — the per-dataset quantile normalisation (RMA, neqc) fitted across each series' train and
   test samples together — is recorded but not tested: the deposited series matrices are already normalised
   by the original submitters, so the input to that step is not retrievable. Fidelity F3.

**N0239 (10.1038/s41598-020-73942-z).** No A, B, C or K condition was run, by section 5 of the brief. The
only out-of-sample estimate the paper gives for its primary target is the Random Forest's own out-of-bag
vote AUC; there is no held-out set and no cross-validation wrapping the pipeline, so the fit scope of the
all-sample normalisation cannot be varied against held-out samples without inventing a split the authors did
not use. Reason code NO_CV_METRIC, verdict reproduced on A0 (0.9906 against the published 0.99), fidelity F2.
No `results/reproduction/N0239_metrics.tsv` is written, because the shared metrics contract requires A and B
with matching seeds; the A0 forests go to `results/reproduction/N0239_a0.tsv` instead. The paper's human
GC6-74 task does carry an assessable L2 path and is flagged in `meta.yaml` for a separate commission.

**N0265 (10.3390/cells9081820).** No condition was run. The cohort is fully reconstructed — all 229 samples
and every per-series count of Table 1, once the interchanged accessions of its two healthy-cfDNA rows are
read the right way round — but GSE77269 deposits no processed values at all (0 data rows per array; only a
932 MB tar of 450k IDATs), and those 20 arrays are 20 of the 35 HCC solid tumours. No IDAT pipeline (minfi,
illuminaio, sesame, RnBeads, wateRmelon, methylprep) is installed in either environment. Reason code
RAW_MISSING with ENV_FAIL as the proximate cause; no `_metrics.tsv` is written, only
`results/reproduction/N0265_not_run.tsv`.
Leak reclassification recorded with it: the established paths are **L1** (Table 2's caption: "The features
were selected from the complete dataset") and **L6** (the authors attribute their near-1 AUROC to tuning on
AUROC), both at E1. The L2 path the triage row recorded is **not established**: BMIQ rescales each array's
type II probes against that same array's type I probes and RnBeads applies it array by array, so the quoted
sentence describes the combined set object and a label-free shared-site intersection rather than a
cross-sample estimator. Recorded as the audit's reading, with the quote, under LEAK_UNCERTAIN.

## 2026-12-31 — corrections after the first Verifier pass

The Verifier's review (`docs/review/verifier_01.md`) found defects that are corrected here rather than argued
with. Recorded so that the change is visible against plan v1.0.

1. **Matthews correlation moved out of the accuracy family.** It runs from −1 to 1 and a difference in it is not
   a difference in percentage points of accuracy. It now forms its own family, which changes the accuracy-family
   statistics reported before this date.
2. **Mean rank is not a performance metric** and joins the p-values in the list of values that are recorded per
   study but never enter the performance tables or the ranking analysis.
3. **A paper enters the pooled summary only if its two arms are scored on the same samples.** The condition is
   now checked against the saved per-sample predictions instead of being assumed, and a paper that fails it is
   reported on its own with the reason in the study table. This removes P0417, whose corrected arm restores a
   cohort the authors excluded after seeing its results, so A and B cover different patients.
4. **The ranking analysis was rebuilt.** It now respects the direction of each metric, so that for an error the
   smallest value is the best method; it drops ties, which are not reversals; it excludes mean rank; and it
   counts each paper once rather than once per metric.
5. **The single-step condition count** quoted in the text was the number of rows in the ablation table. It is now
   the number of distinct study-and-condition instances.
6. **Statistics by leakage class and the cluster bootstrap are computed within each metric family.** Pooling them
   across families was a violation of the plan that had gone unnoticed because it was not printed in the text.
7. **The sensitivity analyses the plan requires are implemented**: excluding papers settled only by released code,
   excluding papers reimplemented with an assumption, excluding single-split evaluations, and the 1 and 5 point
   bands.
8. **P1221 had no study file** and was therefore invisible to every table. It now has one, and is reported with
   the reason it is not yet in the pooled summary.
9. **Two citations corrected.** The first author of the drug-response preprint is given as an initial, as the
   record has it, and the sentence citing Ambroise and McLachlan now states what that paper shows.
10. **Repetition counts below the plan's floor.** Three studies were run with fewer repetitions than the plan
    sets, because of the load on the shared machine. They are left as run and the shortfall is visible in the
    `n_seeds` column of the performance table rather than hidden.

## 2026-12-31 — the verdict audit caught a deviation

The mechanical reapplication of the plan's conclusion rule found one recorded verdict that contradicted it.
N0084 was recorded as Maintained because the difference between its two arms (0.048 years of median absolute
error, interval −1.50 to +1.41) falls inside the plan's no-change band. But its A0 reproduction is
`not_reproduced` at 23.4% relative error, and the plan applies the clause on an unreproduced baseline before
the clause that would make it Maintained. The verdict is now **Inconclusive**; the band finding is kept as a
note on the study, because it remains true and is what the comparison measured. Nothing about the study's
numbers changed.

This is what the audit is for, and it is reported in the manuscript rather than quietly fixed.

## 2026-12-31 — the second verifier pass

A second Verifier pass reported 26 findings against the manuscript and its tables. The substantive ones are
recorded here with what was done.

**Two verdicts were changed because they had been recorded on grounds the plan's clauses do not provide.** The
plan fixes its criteria before the results are seen and applies its clauses in a stated order, so the remedy
for a verdict reached on another ground is to apply the rule as written, not to widen the rule after the fact.
Neither change was made to the plan.

* **N0004** was recorded Inconclusive on the ground that the six methods lie within 0.2 pp of one another
  under condition B, far inside each method's own interval, so the dataset cannot decide the ranking. That
  reading is sound and is kept as a note, but the plan's Inconclusive clause fires only on a failed A0 or on a
  Delta interval wider than 20 pp containing zero; this paper's A0 is `no_published_value` and its interval is
  [0.00, +0.91] pp. The plan's Reversed clause does fire, because the proposed method is tied first under A
  and fourth of six under B. Recorded **Reversed**.
* **P0417** was recorded Reversed on the ground that the paper's headline significance claim does not survive
  restoring the cohort the authors excluded after seeing its results. The plan's Reversed clause requires a
  comparator to overtake the proposed method, and none does: BlockForest keeps the best mean and median rank
  over all 21 cohorts. The Attenuated clause requires 5 pp or an advantage halved; the mean C index difference
  moves 0.0266 → 0.0188, which is 0.78 pp and a ratio of 0.71. The plan states that its verdict concerns
  predictive performance and not the paper's finding as a whole. Recorded **Maintained**, with the loss of
  adjusted significance (Holm p 0.031 → 0.330, interval now covering zero) reported beside it, which is the
  substantive result for that paper and is what the manuscript states.

**Two steps were reclassified, which moved the central per-step result.** The split the per-step analysis
turns on is whether a fitted step was allowed to see the labels. Two batch corrections were on the wrong side
of it: N0203's surrogate variable analysis (design `model.matrix(~labels)` over all 602 samples) and N0061's
ComBat (`mod = model.matrix(~subtype_group)` over all 378). Both were being counted as "fitted on the inputs
alone" because the code classified by step family. They are now classified by what their design matrix
contains, which is recorded in `scripts/visualization/common.py` with the evidence for each. The inputs-only
maximum falls from 41.5 points to 4.2 and the labels-side maximum rises to 41.5. Both editions were rewritten,
and the manuscript now states the reclassification and its size explicitly, because a reader applying the
split to their own code has to make the same judgement.

**The mechanical verdict audit had a dead clause.** `analyse.py` compared a raw difference on a 0–1 scale
against 5 rather than 0.05, so the Attenuated clause never fired, and it took the absolute value, which would
have called a five-point gain an attenuation. Fixed. With the clause live, three recorded Reversed verdicts
are flagged against an implied Attenuated; these are not contradictions, because Reversed is applied before
Attenuated and its other clauses — a corrected interval reaching chance, or a comparator overtaking — are not
columns of the aggregated tables. The audit now distinguishes a verdict recorded earlier in the plan's order
(consistent, resting on a clause checked in the study's own record) from one recorded later (a contradiction).

**Several counts and framings were corrected**: the abstract named the AUROC maximum where the accuracy family
is larger; the verdict breakdown included the held-out paper against a denominator that excluded it; one
sentence attributed one paper's value to another; "that single step accounts for 51.6 points of 34.5" was
arithmetically impossible, and the honest statement is that correcting that step alone overshoots the fully
corrected arm; the search funnel attributed a retrieval cap to deduplication; the exclusion reasons are now
grouped by kind of obstacle, which shows access (124) above the residual scope category (92), so the previous
"access was not the main obstacle" is withdrawn; the self-reported-leak section over-read one genuine stated
risk plus two plain methods sentences as three self-criticisms; the null-PCA simulation result was stated as
an absolute where it is a median whose maximum is +0.070; and a cited self-correction's 0.987 was used as
reassurance its own authors decline to give it.

**Still outstanding** and recorded as such: twelve papers run below the plan's repetition floor and only two
were recorded; the computed sensitivity analyses are not yet reported in the text; and the Methods promises
that papers settled only by released code are counted separately throughout, which the text does not yet do.

## 2026-12-31, later — four further corrections, and one deviation put on the record

**Every quotation in every study file is now checked against its paper.** `scripts/screening/check_triage.py`
had enforced verbatim quotation for the triage tables since the beginning; the study files, which carry the
evidence the per-paper sections rest on, were never checked. `scripts/screening/check_quotes.py` now does it
for all 308 article quotations in 60 studies, and `tests/test_quotes.py` fails the suite rather than leaving
it to a reader. Three quotations were not the paper's own words: one summarised a sentence into a different
claim ("three genes were selected" for "a reduced gene signature was proposed as the final feature selection
for this classification task") in the study the manuscript's label-visibility section rests on most heavily;
one added a word ("the predictive accuracy of the model" for "the accuracy of the model"); and two carried a
section pointer inside the quotation marks. All are corrected. Everything else that failed was typography —
an interposed citation number, an XML entity, lost superscript markup, Greek spelled out in ASCII — or was
not a quotation of the article at all but of released code, installed package source, supplementary material
or a table. Where a quotation comes from is now declared in the record rather than guessed from its text, and
figures read from a table are recorded under their own key instead of inside a quotation.

**A verdict recorded earlier in the plan's clause order must now name the clause it rests on.** The previous
pass established that such a verdict is consistent with the rule, because the clauses above the one the
aggregated tables reach are checked in the study's own record. That defence is only worth anything if the
study says *which* clause. Five verdicts were flagged, of which three named their clause and two did not; the
audit now reports an unexplained early verdict as a contradiction, and `tests/test_verdicts.py` enforces it.
Both gaps were closed by writing the clause out, not by relaxing the check. One of the two is worth naming:
the ADHD paper's corrected AUROC interval is [0.426, 0.490], which lies *entirely below* the 0.5 chance level,
whereas the Reversed clause is written for an interval that *includes* chance. Reversed stands, and the record
now says in terms that the clause's wording does not reach this case and that the plan has not been amended to
make it fit. The other rests on condition D, this audit's own simple baseline, overtaking the paper's pipeline
by 15.5 accuracy points once every step is confined to the fold; that the overtaking comparator is a condition
of our design rather than a method the paper published numbers for is now stated beside the verdict.

**The rankings result is no longer one paper's.** At 47 papers, all nine reversals and both changes of winner
come from two papers, and the eight pairs contributed by the other six do not reverse. Both editions said "all
from a single paper" and now say what is true. The second of the two is worth its own sentence, and has one:
three of its four methods score *higher* after correction, and the change of winner is a reordering inside a
four-point band. A change of winner does not require anyone's performance to fall.

**Deviation on the record**: section 11 of the instructions asks for about 100 repetitions per simulation cell.
The grid was run at 50, across 175 cells covering every axis the section names — sample size, feature count,
signal strength, class balance, feature correlation, number of features selected, and all of the listed leak
kinds including NMF. Both editions print the cell and repetition counts from the data rather than from the
plan, so the figure a reader sees is the figure that was run. The reduction was made because the section also
directs that the real-data reanalysis takes priority over exhausting the grid, and the confidence intervals at
50 repetitions already separate the positive and negative controls by a wide margin; it is recorded here
because a deviation nobody wrote down is indistinguishable from one nobody noticed.

## 2026-12-31 — N0063, N0073, N0110, N0286: deviations recorded by the study agent for the four papers of this batch

All four were fixed before the conditions were run and nothing was tuned towards a published value; where a
published number could not be reached it is recorded as a non-reproduction rather than repaired.

**N0286 (10.1007/s12672-026-05167-x).** Two substitutions, both because the paper's R steps have no Python
equivalent: glmBoost became an L1-penalised logistic regression and the custom `SHAP12.msvmRFE.R` became
scikit-learn's `RFECV` with a linear SVC. The second is visible in the result: `RFECV` keeps 5 genes where the
paper's mSVM-RFE kept 25, so the three-way selector intersection comes out at 3 genes (JUP, MAPK13, SPP1)
rather than the paper's 6. The paper fixes no number — "the optimal number of features was determined based on
the minimum cross-validation error criterion" — so this is recorded, not tuned. Everything upstream reproduces
exactly from the authors' own deposited matrices (456 DEGs, 267 up and 189 down; 45 DE-RSRGs), and the ComBat
question was settled against those matrices rather than inferred: the batch-only design reproduces their
`merge.normalize` sheet to 6.9e-14, the label-bearing design differs by up to 14.63, so this is a scope-of-fit
correction and not a design-content one. Also: `brier` and `logloss` rows were dropped from the metrics file,
because the ten algorithms do not all expose a calibrated probability and those two metrics would otherwise
carry unequal seed counts across conditions. They are not metrics the paper reports.

**N0063 (10.1371/journal.pone.0346063).** Three deviations.
1. The paper names GSE40888 and gives 22 asthmatic and 13 control children for it, while the series deposits
   105 arrays. Only its 35 unstimulated ("M (no stimulation)") arrays give those counts, and uniquely so; that
   subset is used. METHOD_UNDERSPECIFIED.
2. **The published differential-expression count cannot be reached.** The paper reports 775 up and 771 down at
   BH < 0.05; a correctly merged, quantile-normalised, ComBat-corrected matrix of the same 283 samples gives
   26, and the figure is 0 to 95 under every variant tried (per series, raw, quantile only, ComBat only,
   Welch instead of limma). The selection rule was therefore changed from the threshold to the **rank at the
   paper's own reported count** — the top 15 iron-metabolism genes by limma p-value — which recovers 13 of the
   paper's 15 named IMRDEGs. Identical in every condition. This is the study's F3 assumption.
3. The gene-count search was reduced from the paper's scan of 1..15 to the grid 1, 2, 4, 8, 15 with a 3-fold
   inner loop, identically in every condition. The reduction is inert: the chosen count was **1 in all 200
   folds of all twelve conditions**, which is itself worth recording, because the paper's case for "four
   genes" rests on a curve a fold-confined search does not reproduce.

**N0073 (10.1016/j.jgeb.2026.100715).** Two substitutions and one untestable path.
1. **RAW_MISSING.** GSE107746 deposits only a log2 FPKM table. The edgeR low-expression filter and the TMM
   normalisation cannot be rebuilt or varied, so that L2 path is recorded as untestable rather than measured;
   a top-4,000-by-variance filter stands in, identically in every condition.
2. WGCNA's `cutreeDynamic` has no Python implementation, and average linkage on the topological overlap matrix
   collapses to two giant modules at every cut from 2 to 300 clusters, so it cannot stand in either. **Ward
   linkage cut at 40 clusters** with a minimum module size and the paper's eigengene merge height is used
   instead, giving 12 oocyte and 10 granulosa modules. Identical in every condition, and the structure behaves
   as the paper's does (dominant eigengene |r| with ordered stage 0.904 and 0.876).
3. The integrated-panel and selected-hub feature spaces were not rebuilt; the ranking comparison uses the
   three spaces that were, which is stated wherever the comparison appears.

**N0110 (10.3389/fbinf.2026.1794098).** The most consequential correction in this batch is not a deviation but
a reading. **This paper's DGEA and all four of its selectors are fold-confined as published** — "each fold
became the internal validation set while the remaining 4 folds were used for DGEA and feature selection for 5
iterations of the analysis in total for each classification task" — so the triage classification of those
steps as leaking was wrong, and the `not_leakage` block now records them with that quotation. The condition in
which all three steps see every sample is reported as the upper bound it is and not as the authors' practice;
the condition that represents their practice is **K_zscore**, with only the standardisation unconfined, which
is the one step they name and apologise for in print.
1. **COMPUTE.** The panel budget was reduced to make twelve conditions affordable: one 500-tree forest in
   place of 1,000 reseeded optimised forests, SVM-RFE at a quarter of features per step in place of 0.1 %, one
   hyperparameter setting per selector in place of exhaustive grid searches, and a top-50 panel straight from
   the rank aggregation. Identical in every condition. Ten seeds rather than twenty for the merged-cohort arm.
2. DESeq2 on counts is replaced by limma's moderated t on log2 TPM with each dataset centred on its own
   fitting-row means, standing in for batch as a DESeq2 covariate; 2,402 DEGs against the paper's 2,800. The
   gene lengths for the two count-only cohorts are recovered from the GDC files' own count-to-TPM ratios.
3. **One supervised step cannot be confined by this task's folds.** The GTEx non-tumour male-versus-female
   exclusion filter needs the 29 female GTEx samples, which are not rows of the male-only task. It is computed
   once on all 77 GTEx samples and held identical in every condition; the 48 GTEx males are the non-tumour
   class of the evaluated task, so their labels do reach it, and the measured Delta is a lower bound by that
   much.
4. **The dominant mechanism is a choice, not a fitted step, and is measured outside the A/B design.** The
   reported panel and evaluation model were picked by comparing performance on the same two external datasets
   whose AUROC is the headline. With everything else at condition A, the mean of the two external AUROCs runs
   0.8615 to 0.9010 across the paper's four models, so choosing the best on those sets is worth 1.35 points
   over the average and 3.95 over the worst — and the per-dataset winners come out exactly as the paper
   describes them, SVM on GSE236932 and random forest on GSE188715. Recorded in `studies/N0110/results_l6.json`.

**One verdict in this batch needed its rule checked against its reading, and one needed its clause order
respected.** N0063's corrected arm has a bootstrap interval of 0.502 to 0.593 against a chance level of 0.5:
the Reversed clause asks whether that interval *includes* chance and it misses by one thousandth, so
**attenuated** is recorded with the reading in `conclusion_rule_note` (`studies/N0063/chance.json`). N0073's
granulosa arm does satisfy the Reversed clause — the DE panel is the best granulosa space under A at 0.8838
and falls to last under B at 0.7116, beaten by all eigengenes at 0.8569 — but its Delta interval is 34 points
wide and straddles zero on 71 libraries, and **Inconclusive is applied before Reversed**, so inconclusive is
what is recorded for it and for the oocyte arm. Neither reading is suppressed; neither is promoted to a
verdict the plan's clauses do not give.

## Batch of 2026-12-31: N0464, N0453, N0516, N0513

**N0464 (10.3390/genes17070830).** The third paper in the audit whose ComBat design matrix contains the
outcome, and the one that was commissioned to separate the design from the scope. Two conditions were added
beyond the plan's scheme for that purpose: `E_all_unsup` (condition A with the labels removed from ComBat's
design, the fit still over all 168 samples) and `E_K_unsup` (condition B with only ComBat moved to all samples,
design `~1`). They are not C or K conditions, because what they move is not a step's *scope* but its *content*,
which the plan's `leaky` mechanism cannot express; the condition table in `studies/N0464/run.py` is therefore
written out by hand. The result repeats N0061's: with everything else in-fold, labels in the design 0.9579 >
in-fold 0.9473 > all-sample design `~1` 0.9445, so the unsupervised all-sample fit is **worse** than the
in-fold fit and the design carries the whole effect.
1. **The probe-to-symbol rule is not stated and was fixed by the paper's own gene count.** A probe annotated
   with several symbols is expanded to each of them, giving 17,574 shared symbols against the paper's 17,573;
   dropping such probes gives 16,433 and keeping only the first 16,911. Chosen before any condition was run.
2. The hub-gene rule is the top seven by `MeanDecreaseGini`; the paper's is the top eight followed by dropping
   SNORD116-4 for absence from the validation platforms. The two differ by one gene, held identical in every
   condition. The reconstruction recovers five of the paper's seven hub genes and independently ranks
   SNORD116-4 in, which is corroboration of the ranking rather than of the final list. Condition A0 fixes the
   paper's own seven named genes.
3. **The triage's L6 is withdrawn.** The seven genes are fixed by the Gini rank and by platform coverage, the
   classifier is `glm` with no tuned parameter, and no sentence chooses anything by the reported AUC.
4. ComBat and limma were validated against the authors' own package versions rather than reimplemented blind:
   agreement with `sva::ComBat` 3.58.0 to 1.95e-14, and identical DEG counts to `limma` 3.66.0.

**N0453 (10.1155/2019/7294582).** A new leak shape for this audit, and the amendment is the distinction
itself. **The leaking step is the evaluation protocol**: K-means is fitted on every sample, the samples far
from their centroid become the training set and, in the paper's words, "The remaining samples are used as the
testing subset". Moving the step inside a fold cannot correct the published number, because the published
number is not a cross-validated score. This is recorded as a **substitutive** rather than additive leak, and
the study reports two things that must not be conflated: A0 on the paper's own constructed split, never
differenced against B; and a genuine same-sample A/B/D triple under stratified 10-fold cross-validation in
which only the border rule's fit scope changes. The size of the substitutive part is reported as the
composition of the split, not as a delta.
1. **METHOD_UNDERSPECIFIED, two internal contradictions.** The prose keeps the samples *far* from the centroid
   and Step 6 of Algorithm 1 writes the inequality the other way; the prose says "the cluster average distance"
   while Equation (2) divides by N. Four readings were enumerated at six values of eta before any condition was
   run. The prose's reading is used, and the evidence that it is right is Bcwo, where it reproduces the
   published accuracy, MCC, sensitivity and specificity to three decimals (0.9747 / 0.9361 / 0.9909 / 0.9691
   against 0.975 / 0.936 / 0.991 / 0.969). Wbcd's published row is internally consistent and implies a
   55-sample test set with 16 positives; this reading gives 65 with 12, and the gap is left open rather than
   closed by searching eta.
2. `rba4.core`'s leaky-resampler path asserts that the first n returned rows are the input rows, which only an
   *over*-sampler satisfies, so a leaky K-means *under*-sampler cannot go through it. The A/B/D triple is
   hand-rolled in `studies/N0453/run.py`; `oof` is used only for the SMOTE comparator pair.
3. `A0_refit` carries a caveat: re-estimating the border rule inside the paper's own training set applies the
   same rule a second time (Bcwo 249 training rows to 91), which measures the rule compounding, not a
   correction.
4. eta is set per dataset with no stated criterion and the Conclusion says its effects remain to be explored.
   Recorded as a selection concern under METHOD_UNDERSPECIFIED, **not** as an established L6, because no
   sentence says it was chosen on the reported score.

**N0516 (10.1038/s41598-024-65161-7).** The triage's L5 and L2 are **withdrawn**, and the withdrawal is the
finding. The paper's text and Figure 5 legend say the dataset is rebalanced by SMOTE and then split; the
released `celltype_classification.py` splits first, treats outliers on the training rows with the test-set
line commented out, fits the scaler on the training rows, and oversamples afterwards. Section 7 requires the
version matching the published result to be identified, and the paper's own arithmetic identifies it - the same
Results paragraph says the test set is "216 cells (real data)", which the text's order cannot produce, and
216 = 162 beta + 54 alpha is exactly a stratified 25% of the cleaned 647/214, with 970 = 485 + 485 after SMOTE,
matching the authors' deposited `Y_train.csv` and `Y_test.csv` row for row. The deposit settles it a second
time value by value: `released_X_train.csv` lies exactly in [0, 1] while `released_X_test.csv` runs to
[-1.5000, 5.1957], which only a scaler fitted on the training rows produces, and this audit's reconstruction
matches both to 1.8e-15 and 4.4e-16 in the authors' own row order.
1. **What is established at E1 instead is L6**, on the authors' own `test_OptimalNumberOfFeatures.xlsx`: five
   feature cutoffs, five scores on the same 216 test cells (0.83, 0.85, 0.86, 0.85, 0.81), and the largest of
   them is the published 0.86.
2. **The published "area under a ROC curve" is balanced accuracy.** The released `performance_scores()`
   computes `roc_auc_score(y, Y_predict)` from hard class predictions, which for two classes is identically
   (sensitivity + specificity) / 2. The primary metric for this paper is therefore recorded as
   `balanced_accuracy` against the published 0.86, with the genuine probability-based AUROC (about 0.94)
   carried beside it. The same pattern was found in N0453, whose "AUC" of 0.969 is likewise (0.9375 + 1) / 2.
3. **F3, for one assumption.** The published feature-count curve comes from the Optuna-optimised XGBoost whose
   parameters are in an undeposited `.pkl`, while the released main pipeline uses library defaults, so neither
   is available as "the paper's setting". One fixed setting is used in every condition. With the defaults the
   five cutoffs score 0.812/0.812/0.840/0.840/0.793 and with the setting used here 0.858/0.855/0.846/0.821/
   0.812, against the published 0.83/0.85/0.86/0.85/0.81 - every value within a few points, neither putting the
   maximum at 116. That the peak is not reproduced is stated rather than smoothed over, and nothing in the L6
   finding depends on it.
4. The released `DataTransform` loops over `x.iloc[:, 5:]`, so five real features (glucose, age, BMI,
   insulin_SI, g_barycenter) get no outlier handling at all. Reproducing that is what makes the match to the
   deposited matrices exact - with the loop starting at column 0 the disagreement is 0.51 on a 0-1 scale - so
   it is kept, identically in every condition, and pinned by a test.
5. Three inner folds rather than five for the feature-count selection, and the outlier step fitted with
   `novelty=True` in every corrected condition because the released `fit_predict` form has no out-of-sample
   version. Condition A0 keeps the released form, including that the commented-out line leaves the test rows
   with no outlier handling at all.
6. **Two grouping defects are reported beside the result and not inside A - B.** Each islet was imaged twice,
   at 2.2 mM and again at 16.7 mM glucose, so the 1932 rows are 966 cells twice over; the pairs are
   recoverable from the deposited numbering and the recovery is verified (`cell_area` across the pair
   r = 0.981 against r = -0.036 shuffled), leaving 431 physical cells behind the 861 cleaned rows, 430 of them
   present twice and split at the row level. Separately the 861 cells come from 7 islets of 3 donors, also
   split without regard to either. Neither is a preprocessing step, so neither is something the correction
   could repair; both are measured.

**N0513 (10.1016/j.xcrm.2026.102919).** Not run. **LABEL_MISSING**, with CODE_MISSING and RAW_MISSING
secondary. The reported 0.951 is a cross-validated AUC for identifying cluster 1 of MEFISTO Factor 4, and that
cluster assignment is read by the released script from `ibis_common_mefisto_2025_slow_with_clusters.rds`, a
trained model object the Zenodo record does not contain; neither deposited clinical table has any column naming
a cluster, factor, endotype or risk class. Refitting MEFISTO would give a different Factor 4 and therefore a
different target, so A and B could not be scored against the same labels - **the quantity being predicted is
itself an output of the steps under test**, the same structure as `studies/S001`. Section 9's projection
question is answered rather than waved at: for a MOFA-family model the out-of-sample map is least squares onto
the fixed weights, and `studies/N0513/pipeline.py` verifies it returns the fitting rows' own scores to 0.0 on
the deposited cytometry matrix - it exists, the paper simply does not use it ("The external validation cohort
underwent MEFISTO modeling to obtain denoised multi-omic data"), and it cannot be applied here because no
weight matrix is deposited. One finding needs no data at all: the released cross-validation holds the tree
structure fixed, taking `fft$trees$best$train` - chosen on all the training data - and refitting only a leaf
scorer inside each fold, so the cues, directions and thresholds had already seen every fold. The brief for this
study described N0513 as a pan-cancer BIDIFAC+ paper; the triage row, the implementation queue and the deposit
all agree it is this one, and the accession was followed.

## 2026-12-31, third pass — the baseline comparison, and one caveat on an interval

**Condition D was being computed and never aggregated.** The plan asks, of every paper whose claim rests on a
comparison, whether the gap to a simple baseline survives the correction. Seventeen studies had run such a
baseline and recorded it in their own files, but `scripts/statistics/aggregate.py` emitted only the `C_`/`K_`
conditions, so `ablation.tsv` held no D row at all and the plan's question had never been answered in the
aggregate. `performance.tsv` now carries `D`, `delta_B_minus_D` and `delta_A_minus_D` wherever a study ran
one, empty elsewhere rather than zero, and both editions report the result. It is not the result the leakage
question would predict: in six of fifteen the fully corrected pipeline lands below its own simple baseline,
and in five it is below even in the published order of operations.

**A caveat on one study's intervals.** `scripts/rba4/metrics.py` was corrected mid-session so that
`paired_ci` catches `IndexError` as well as `ValueError` on a bootstrap draw holding one class only; before
that fix the function crashed instead of skipping such a draw, which affected every small-n study that
reached one. One study (N0428) was run against the pre-fix copy. Its primary metric is accuracy, which cannot
be raised by the change, and its point estimates are unaffected; its confidence intervals were computed under
the older draw-dropping behaviour and are recorded as such rather than silently carried forward.

**A third instance of the label-bearing design.** N0464 joins N0203 and N0061, and is the first where the
effect is small: 0.958 with the labels in the design, 0.947 in-fold, 0.944 all-sample without them — 1.3 AUROC
points, against 34.5 accuracy points in the first. The three-arm ordering repeats exactly; the size does not,
because the corrected arm already stands at 0.947 and there is almost no room above it. `LABEL_AWARE` in
`scripts/visualization/common.py` now carries all three pairs with the evidence for each, so the per-step
split and Figure 3b classify this one correctly too.

**A leak class the A − B construction cannot measure.** N0453's oversampling procedure constructs the
evaluation split rather than preceding it, so A − B is zero by construction (0.0000 and −0.004, both intervals
straddling zero) and reading that as a harmless leak would be exactly wrong. The finding rests instead on
scoring an honestly fitted model on each side of the rule's own partition: 6.7 points of Matthews correlation
easier on the interior in one dataset, 1.6 points harder in the other, where the damage is variance and not
bias. The limit of the instrument is now stated in both editions rather than left for a reader to infer.
