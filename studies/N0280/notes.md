# N0280 — a headline computed on the training cohort, and six fitted steps behind it

## The claim

> "(D) ROC curves showing the predictive performance of the random forest model in the TCGA training
> set. The model achieved AUCs of 0.976, 0.972, and 0.950 for 1-, 3-, and 5-year survival predictions,
> respectively."
> (Figure 4 caption)

0.976 is the first performance value in the abstract's orbit and so, by the plan's section 5 rule, this
study's representative value. It has to be said plainly what it is: **a resubstitution value**. The caption
says so itself — "the random forest model in the TCGA training set" — and the TCGA cohort of 177 patients is
the cohort the random survival forest was fitted on. No cross-validation stands behind it and no sample was
held out from it. The paper's own out-of-sample numbers are the GSE57495 ones, 0.784 / 0.702 / 0.522 at one,
three and five years, and the merged-cohort ones, which are partly in-sample because the merged cohort
contains the training cohort.

So this study has two separate questions in it, and they must not be run together:

1. does the published arrangement reproduce? (condition A0, below: yes, all nine published AUCs within
   2.3 pp)
2. what does confining each fitted step to the training folds do? (conditions A and B, below)

The second question cannot be asked of the paper's own cross-cohort arrangement, because A and B have to
score the same samples and a train-on-TCGA / test-on-GSE57495 split has no samples in common between the
arms. The paired comparison is therefore run over a shared 5-fold cross-validation of the pooled 240
samples, with the same folds, seeds, model, grid and metric in both arms. That is recorded in meta.yaml.

## The six fitted steps

The paper's order of operations, every step of it fitted on the pooled 240 samples before the TCGA cohort is
separated out as the training set:

| name | what it is | class |
|---|---|---|
| `batch` | limma/sva correction across the TCGA and GSE57495 cohorts | L2 |
| `gsva` | the Gaussian kernel estimate of each gene's distribution across the samples, inside GSVA | L2 |
| `subtype` | the survival filter on the metabolic pathways, then the clustering into three subtypes | L1 + L3 |
| `genes` | the limma contrast between subtypes, then the univariate Cox screen | L1 |
| `zscore` | "Expression data were Z-score normalized" | L2 |
| `tuning` | the best of 117 algorithm strategies, chosen by the C-index that is then reported | L6 |

Three of these deserve a sentence of their own.

**`gsva` is a fitted step and the paper does not know it.** GSVA's expression-level statistic for gene *i* in
sample *j* is a Gaussian kernel estimate of gene *i*'s distribution *across the samples in the matrix*, with
bandwidth sd/4. Every sample's pathway score therefore depends on every other sample's expression. Running
GSVA once over all 240 pooled samples carries the held-out patients into the features, and nothing in the
paper flags it, because to the authors GSVA is a scoring function rather than something that is fitted. It
is separated here as its own path. The in-fold version is not an invention of this audit: GSVA's own C
routine `matrix_density_R` already takes the density samples and the evaluation samples as two separate
arguments.

**`genes` reaches into the cohort the paper calls external validation.** The Methods say it outright:

> "Prognostic genes were identified by univariate Cox regression analysis from the TCGA-PAAD and GSE57495
> cohorts. Expression data were Z-score normalized, with the TCGA cohort used for training and GSE57495 plus
> the combined dataset for validation."
> (Materials and methods > Machine learning algorithms for metabolic prognostic model construction)

and the Results give the mechanism:

> "Univariate Cox regression analysis was conducted on 627 genes from the TCGA, GSE57495, and combined
> cohort. ... After their intersection, a total of 47 bad genes and 12 good genes were selected for
> subsequent modeling (Fig. 4A)."
> (Results > Genes associated with pancreatic cancer prognosis identified by univariate Cox regression
> analysis)

The intersection is the point. GSE57495's survival labels decide which genes enter the model, and GSE57495
is then presented as the independent validation cohort. The 0.784 that the paper reports there is not an
external validation of a model chosen without reference to it.

**`subtype` is not the "target is a product of the pipeline" case, and that matters.** The three metabolic
subtypes are derived from the data, but the thing being predicted is overall survival, an outcome external
to the pipeline. The subtypes only decide which genes the next step contrasts. So, unlike a study whose
labels are its own clusters, every condition here predicts the same real outcome for the same real patients,
and the A-versus-B comparison is well posed.

## What was looked for and was not there

A batch correction whose design matrix carries the outcome is a different mechanism from one merely fitted
on all samples, and it was looked for specifically. The paper names "limma" and "sva", gives no model
formula, no covariate list and no mention of protecting a variable of interest, and released no code. No
variant with the outcome in the design was run, because that would be measuring a method the paper gives no
evidence of having used. If the authors did pass a subtype or risk term to `removeBatchEffect` or `sva`, the
`batch` path measured here understates that step. This is recorded in meta.yaml under
`leakage.checked_and_absent`.

The Limitations section names neither the batch correction, nor the pooled GSVA, nor the Cox screen that
crosses into the validation cohort. In full, it names "the lack of experimental validation" and that the
model "has not yet been tested in a prospective clinical setting".

## The pathway screen: a finding in its own right

The paper reports that "By GSVA and KM survival analysis, 27 metabolic pathways were significantly
associated with survival" out of 41. Reproducing that count turns out to pin down how the screen was done,
and the answer is not flattering:

| screen | pathways kept, of 40 |
|---|---|
| median split, log-rank | 4 |
| univariate Cox on the continuous score | 6 |
| cutpoint maximised from the 20th to the 80th percentile, uncorrected p | **22** |

Only the third reproduces the reported 27 of 41, and it is what `survminer::surv_cutpoint` — a package the
paper names — does: it scans cutpoints, keeps the one that maximises the log-rank statistic, and reports the
nominal p of that maximum without adjusting for the search. So the paper's set of "pathways significantly
associated with survival" rests on an optimal-cutpoint search whose p-values were never corrected for it,
and more than three quarters of the apparent significance is manufactured by the search: a median split at
the same threshold keeps 4.

This screen is **not** held fixed across conditions. It sits inside the `subtype` stage, so in condition A it
is fitted on all 240 samples and in condition B it is refitted inside each training fold, like everything
else in that stage. It is part of what is being measured, not background.

## What reproduces

`prepare.py` rebuilds the pooled cohort from the deposited data: 177 TCGA-PAAD primary tumours with a
positive survival time from the Xena GDC hub plus 63 GSE57495 samples, **exactly the paper's 177 + 63 =
240**, over 17,377 shared gene symbols against the paper's 17,247.

Nothing below was tuned toward any published value; the pathway-screen choice above was fixed by the
reported *count*, and everything else follows from it.

| quantity | paper | here |
|---|---|---|
| pooled samples | 240 | 240 |
| metabolic pathways | 41 | 40 |
| pathways kept by the survival screen | 27 | 22 |
| metabolic subtypes | 3 | 3 |
| subtype sizes | 57 / 111 / 72 | 96 / 73 / 71 |
| subtype survival difference | P = 0.008 | P = 0.000147 |
| differentially expressed genes between subtypes | 627 | **628** |
| genes after the Cox intersection | 59 | 74 |

and of the six genes the paper names as its model's strongest features — MET, CA12, COL17A1 as risk and
"C10L1", BEX2, VTN as protective — **five are in the 74** (the sixth, "C10L1", is not a current gene symbol).
So are ITGB6 and CD109, the two the paper singles out as showing "significant risk effects in both
datasets".

Condition **A0**, the paper's own arrangement — every step on all 240 samples, the forest fitted on the 177
TCGA samples — reproduces all nine published AUCs:

| cohort | published 1y / 3y / 5y | A0 |
|---|---|---|
| TCGA (the training cohort) | 0.976 / 0.972 / 0.950 | 0.9632 / 0.9755 / 0.9524 |
| GSE57495 | 0.784 / 0.702 / 0.522 | 0.8064 / 0.7221 / 0.5383 |
| merged | 0.919 / 0.889 / 0.859 | 0.9251 / 0.9104 / 0.8867 |

The largest discrepancy is 2.3 pp and the primary one is 1.3 pp, so by the plan's section 7 band the
published value is **reproduced**. What reproduces, note, includes the shape of the thing: 0.9632 on the
cohort the model was fitted on, 0.8064 on the one it was not, and 0.5383 — chance — at five years in the
cohort where no patient dies after 3.1 years.

## A caution about the GSVA reimplementation

The first version of the GSVA step here was wrong and did not look wrong. It ordered the random walk by the
rank *weight* |p/2 − rank| instead of by the rank, which is a one-line slip. The resulting pathway scores had
a plausible range and a plausible standard deviation, were stable across batch-correction variants, and were
**uncorrelated with the real thing**: median Pearson r of 0.06 against GSVA 2.4.9 on the same matrix. Nothing
in a summary statistic would have caught it; what caught it was installing the package the paper names and
comparing.

The fixed version matches GSVA 2.4.9 to a maximum absolute difference of 0.0175 on the 240 × 40 score matrix
(Pearson r 0.9999986), and `tests/test_N0280.py::test_gsva_matches_the_package` pins it there against a
reference written by `gsvaScores(gsvaRanks(gsvaParam(...)))`. Three things had to be right: the bandwidth
(sd/4), the rank convention (R's `ties.method = "last"`), and the walk (order by decreasing rank, weight
|p/2 − rank|, hit normalised by the set's total weight, miss by p − |set|, score = max + min). The
univariate Cox and log-rank reimplementations are pinned against lifelines in the same file.

This is worth recording because it is the failure mode an audit of other people's pipelines is most exposed
to: a reimplementation that is plausible on every summary you would think to look at, and wrong.

## A against B

Five repetitions of 5-fold cross-validation over the pooled 240 samples: the same samples, the same folds,
the same seeds, the same four-algorithm pool, the same budget and the same metric in both arms, pooled over
folds as the paper's single ROC curve is. What differs between A and B is only *where* each fitted step is
allowed to look — which, for the model-choice step, means which algorithm ends up being used and what it was
chosen on. Intervals are 1000-draw sample-level paired bootstraps.

This paper has **six** fitted steps, not five: it also chooses its model, taking the best of 117 strategies
by the C-index on the cohort it then reports. Section 2 of the plan is explicit that when the paper chooses
features, a rank or a model, condition B must choose it by an inner cross-validation. So the plan's B here
is all five preprocessing stages inside the fold **and** the algorithm picked by a 3-fold inner search, and
that is the arm named `B` below, in `results/reproduction/N0280_metrics.tsv`, and in the verdict.

| condition | auc_1y | auc_3y | auc_5y | C-index |
|---|---|---|---|---|
| **A** — the paper's order of operations | **0.6938** | 0.7329 | 0.6683 | 0.6357 |
| **B** — the plan's B: all six steps corrected | **0.6099** | 0.6210 | 0.5553 | 0.5801 |
| C_batch | 0.7052 | 0.7186 | 0.6547 | 0.6369 |
| C_gsva | 0.7104 | 0.7277 | 0.6721 | 0.6403 |
| C_subtype | 0.6940 | 0.7106 | 0.6516 | 0.6307 |
| C_genes | 0.6819 | 0.6881 | 0.6291 | 0.6196 |
| C_zscore | 0.6938 | 0.7329 | 0.6683 | 0.6357 |
| C_tuning | 0.5775 | 0.5874 | 0.5765 | 0.5479 |
| K_batch | 0.5849 | 0.5779 | 0.5946 | 0.5511 |
| K_gsva | 0.5925 | 0.5928 | 0.5559 | 0.5649 |
| K_subtype | 0.5964 | 0.6099 | 0.5838 | 0.5669 |
| K_genes | 0.6229 | 0.6466 | 0.6520 | 0.5768 |
| K_zscore | 0.6123 | 0.6289 | 0.5557 | 0.5826 |
| K_tuning | 0.6703 | 0.6933 | 0.6360 | 0.6220 |

**A − B = 0.0839 [−0.0113, 0.1814]** on the paper's own metric, 0.1119 [−0.0197, 0.2293] at three years,
0.1130 [−0.0964, 0.3506] at five, and 0.0556 [−0.0084, 0.1114] on the C-index. Five repetitions in both
arms, the same folds and the same samples.

### A corner that is not condition B, and is not named as one

The table also carries `B_preproc` and a `Kp_<step>` family. `B_preproc` puts the five preprocessing stages
inside the fold but pins the algorithm to the authors' own RSF, and `Kp_<step>` is that corner with one step
put back on all the data. They are useful — with the algorithm held fixed, the five preprocessing paths read
cleanly in both directions — but they are **not** the plan's conditions, because they leave the sixth fitted
step leaking:

| arm | auc_1y | auc_3y | C-index |
|---|---|---|---|
| A | 0.6938 | 0.7329 | 0.6357 |
| B_preproc — preprocessing only, RSF pinned | 0.6667 | 0.6624 | 0.6113 |
| **B — the plan's B, model choice nested too** | **0.6099** | 0.6210 | 0.5801 |

A − B_preproc is 0.0271 [−0.0207, 0.0755]: moving only the preprocessing into the folds costs about 2.7
points of one-year AUC. A − B is three times that. The naming matters beyond tidiness, because section 10's
aggregation reads the arm literally *named* `B` out of the metrics table and measures every `C_*` and `K_*`
against it; an earlier draft of this study recorded the pinned corner under that name, which would have put
2.71 pp in the cross-study table beside a verdict computed from 8.39 pp. Neither `B_preproc` nor `Kp_<step>`
wears a name the aggregation picks up, and `tests/test_N0280.py` now fails if a pinned corner is ever
recorded as a plan condition. The repository's own contract test catches the other half of it: it asserts
that `A` and `B` carry the same seeds, which is false for as long as the nested arm is a short-seeded extra
rather than `B` itself.

Before reading that as "the leakage did not matter", notice where the honest number already is. The paper's
headline is 0.976 and condition A — the paper's own order of operations, scored out of sample instead of on
the training cohort — is 0.6938. That 28-point gap is **not** a leakage effect and the plan is explicit that
P − B must not be treated as one. It is the difference between scoring a model on the cohort it was fitted
on and scoring it on patients it has not seen. It is by far the largest single thing wrong with the
published number, and no fold boundary anywhere in the pipeline addresses it.

## Which single step carries the effect

| step | A − C_step on auc_1y | on the C-index |
|---|---|---|
| `batch` (the one the paper states) | −0.0114 [−0.0562, 0.0158] | −0.0012 [−0.0211, 0.0180] |
| `gsva` | −0.0166 [−0.0563, 0.0247] | −0.0046 [−0.0256, 0.0188] |
| `subtype` | −0.0002 [−0.0353, 0.0439] | 0.0050 [−0.0156, 0.0300] |
| `genes` | 0.0119 [−0.0199, 0.0489] | 0.0161 [−0.0061, 0.0383] |
| `zscore` (also stated) | **0.0000 [0.0000, 0.0000]** | 0.0000 [0.0000, 0.0000] |
| `tuning` | **0.1163 [−0.0003, 0.2225]** | **0.0878 [0.0218, 0.1534]** |

**The step that carries the effect is `tuning`, and it is the one the paper never mentions.** Holding the
preprocessing exactly as the authors had it and changing only *how the algorithm is chosen* — an inner
search inside each training fold instead of the best of several strategies scored on the cohort that is then
reported — costs 11.6 points of one-year AUC and 8.8 points of C-index, and the C-index interval for that
path is the only one of the six that excludes zero. Each of the five preprocessing paths is worth less than
1.7 points of one-year AUC, and on that metric every interval in the table contains zero, `tuning` included
(its lower bound is −0.0003). The two steps the paper states in its own Methods, the batch correction and
the Z-score, are the two worth nothing at all: −0.0114 and exactly 0.0000.

This is a lower bound on the `tuning` path, because condition A fixes the algorithm at RSF, the paper's own
winner, rather than re-running the best-of-four search; the search can only do at least as well as its own
winner. The other corner of the same path agrees. K_tuning is condition B with only the model choice put
back on the reported folds, and it is worth **6.0 points** of one-year AUC over B (0.6703 against 0.6099) —
the same path, measured from the corrected end, and the largest single move in the whole grid from either
direction.

### The same answer from the corrected corner

The C conditions ask what one correction costs starting from the paper's arrangement. The K conditions ask
the reverse — what one *leak* buys starting from condition B — and because the model choice is nested in all
six of them, they are the cleaner test of each preprocessing step on its own. Measured against B:

| step put back on all the data | K_step − B on auc_1y |
|---|---|
| `batch` | **−0.0250** |
| `gsva` | **−0.0174** |
| `subtype` | **−0.0135** |
| `zscore` | +0.0024 |
| `genes` | +0.0130 |
| `tuning` | **+0.0604** |

Only the model choice buys anything. Leaking the batch correction, the GSVA kernel or the clustering makes
the arm slightly *worse* than B. That is not a broken grid: an all-sample ComBat or an all-sample kernel is
a different representation, not a privileged one, and paired with an honestly chosen model it carries no
advantage — it merely adds a little variance. The two directions agree, which is the useful part. From A,
correcting a preprocessing step changes almost nothing; from B, leaking one changes almost nothing. The gap
between A and B lives in the sixth step.

This also means the A_minus_K_<step> intervals in `meta.yaml` should not be read as that step's effect: they
are large (0.07 to 0.11) only because every K_<step> sits down near B. Read the K family against B.

**`zscore` is worth exactly zero — but only because of the model.** C_zscore equals A, and Kp_zscore equals
B_preproc, to every digit, for a structural reason: a random survival forest splits on ranks, so an affine
rescaling of each feature cannot change a single split. One of the two leaks the paper's own sentence states
therefore cannot affect its result at all, whatever the authors or a reader might assume. A paper can state
a leak truthfully and have it be worth nothing because of the model class it chose.

The nested arms show the other half of that: once the algorithm is chosen honestly, a penalised Cox model is
picked in most folds, and those *are* scale-sensitive, so the Z-score stops being a no-op — K_zscore sits
0.0024 above B rather than exactly on it. The step is harmless here because of a choice the authors made
elsewhere in the pipeline, not because standardising across all samples is safe in general.

The decomposition is mildly **sub-additive**: (A − B) − Σ(A − C_step) over all six paths = 0.0839 − 0.0999 =
**−0.016** on auc_1y, and 0.0556 − 0.1031 = −0.0474 on the C-index. Taken one at a time the six paths almost
account for the whole gap on the paper's own metric, but only because one of them accounts for nearly all of
it; the five preprocessing paths sum to −0.0163 between them.

## The signature does not survive refitting

Condition A keeps the same 74 genes in all 25 folds, because the selection saw every sample. The corrected
arms keep between 5 and 111 genes (median 31) — the supervised screen is an in-fold stage in B and in
B_preproc alike, on the same stages, folds and seeds, so one count describes both — and each fold's set
shares a **median Jaccard of 0.26** with the
all-sample set — minimum 0.026, maximum 0.52. The paper's 59-gene signature is not a stable object: refit
inside a fold, it shares about a quarter of its members with the published one. That instability does not
show up in the AUC, because many of these genes carry the same squamous/basal programme and swapping some
for others changes the risk score very little. It does mean the gene list should not be read as a finding
about which genes matter.

## Verdict

**Reproduction: reproduced.** All nine published AUCs are within 2.3 pp, the primary one (0.976) within
1.3 pp, and the intermediate chain reproduces closely — 628 differentially expressed genes against the
reported 627, three subtypes with a significant survival difference, and five of the six genes the paper
names recovered. Fidelity F3: the authors' data, a reimplementation from the text (no code was released),
with the unstated settings listed in meta.yaml as assumptions.

**Conclusion: Attenuated.** The plan's section 9 rule, applied from the top on the primary metric declared
before the run, `auc_1y`:

1. *Not assessable?* No. The claim is recomputable and A0 reproduces it.
2. *Inconclusive?* No. A0 is `reproduced`, not `not_reproduced`; and while the Delta interval does contain
   zero, the trigger needs a width above 20 pp **and** zero inside, and the width is 19.27 pp
   (−0.0113 to 0.1814). It misses by 0.73 pp.
3. *Reversed?* **No** — and this is where the verdict changed. The test for a predictability claim is
   whether A's 95 % lower bound clears chance *while B's interval contains chance*. The first half holds:
   A's one-year AUC is 0.6938 **[0.6115, 0.7707]**. The second half does not: condition B is 0.6099
   **[0.5033, 0.7084]**, which excludes 0.5 — by 0.33 pp.
4. *Attenuated?* **Yes.** Delta is 8.39 pp against the 5 pp threshold. The other Attenuated trigger, the
   proposal's margin falling by half, just misses: the margin over chance goes from 0.1938 in A to 0.1099 in
   B, which is 57 %.

**How close this is, and why that is stated rather than smoothed.** The verdict sits within about a point of
two different boundaries in the same rule. B clears chance by a third of a point on the one-year AUC, so
Reversed fails; but on the **three-year** AUC B's interval is [0.4723, 0.7633], which does contain chance,
and the Reversed test fires there. The primary metric was fixed as the one-year AUC before the run, so
Attenuated stands — but a study that had declared the three-year AUC primary would have read Reversed off
the same numbers. And the Inconclusive boundary is nearly as near: 19.27 pp of interval width against a
20 pp limit, with zero inside.

Both margins were measured rather than chosen. The chance intervals for A and B are drawn 20,000 times
instead of 2,000 precisely because the Monte-Carlo error of a 2.5th percentile at 2,000 draws is itself
about a third of a point — the size of the margin the rule turns on — and a verdict should not depend on how
many bootstrap samples happened to be taken. The repetition count is the plan's section 6 reduction to five,
and it was fixed by the requirement that A and B share seeds, before any of these intervals were read.

An earlier draft of this study recorded `Reversed` here. That was computed from a three-seed nested arm, and
the two extra repetitions that the plan and the repository's own contract test both require moved B's own
lower bound from 0.4942 to 0.5033 — across the chance level, and the verdict with it. The lesson is not that
one verdict is right and the other wrong; it is that a rule reading a bootstrap lower bound against a fixed
threshold will be unstable whenever the arm lands near that threshold, and this arm does.

Two things this verdict should not be read as.

**It is not a verdict on the 0.976.** The largest single discrepancy in this paper is not a leakage effect
and the plan explicitly refuses to count it as one: 0.976 is a resubstitution value, and condition A — the
authors' own order of operations, merely scored out of sample — is 0.6938. That 28-point gap is the
difference between reporting on the training cohort and reporting on held-out patients, and it dwarfs
everything measured here.

**It is not a verdict on the batch correction.** Within the leakage question, correcting all five
preprocessing steps while keeping the authors' model costs 2.71 pp [−2.07, 7.55], which sits at the edge of
the plan's section 8 no-change band, and the two steps the paper states in its own Methods are worth
−0.0114 and exactly 0.0000. What drives the arm down to the edge of chance is the sixth path: the algorithm
chosen on the reported cross-validation. The authors' Limitations section names neither.

The sharpest piece of evidence for that is not an AUC at all. Wherever the algorithm is chosen inside the
fold, the paper's own winner loses. In condition B it was picked in **3 of the 10** outer folds this run
refitted — LASSO Cox took 5, ridge and GBM one each — and across all six nested arms, 135 folds in total, it
was picked **40 times against LASSO Cox's 57**. (The other 15 folds of B were resumed from the predictions
file, which stores scores but not which algorithm produced them.) So "the RSF model performs best with a
C-index of 0.804" is not a finding that survives being chosen without looking at the cohort it is reported
on. It is the winner of a competition judged on its own results.


