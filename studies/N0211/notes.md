# N0211 — a real prediction claim, reported inside strata the held-out subjects helped define

## What the paper claims

> "For the Cautious phenotype, RF achieved the highest Accuracy (0.89), Precision (0.90) and F1-score (0.93)."
> (3. Results > 3.3. Classification Model Performance and Importance)

Table 4 reports accuracy, precision, recall and F1 for four classifiers inside each of four gait
phenotypes, captioned "Mean (95% Confidence Interval) of k-fold CV". The abstract carries no performance
value at all — it gives the four phenotypes, their fall prevalences (27–68 %) and the TUG cutoffs
(11.95–14.00 s) — so by plan §5.1 the representative target is the first task in the body Results carrying
a performance value, which is this one, and by §5.3 the model is the Random Forest, the classifier the
Introduction names for the paper's own first objective. (The triage row justified 0.89 as "the first in
the abstract"; that is wrong, and `meta.yaml: primary.primary_selection_note` records the correction.)

The paper is unusually careful about what these numbers are for:

> "Note that these results were calculated to ensure the reliability of feature importance and as weights
> used to integrate importance rank, so no statistical tests were performed to show the superiority or
> inferiority of the models." (3.3)

So this is a metric-value claim, not a ranking claim, and §9's Reversed clause for rankings does not apply.

## Is the thing being predicted a product of the pipeline?

**No.** This is the first thing to settle, because N0211 was flagged alongside N0123 as a paper that might
predict its own pipeline's output.

The label is fall history in the previous year, read from the GSTRIDE column "Falls during the last year -
prior to test (YES/NO)". It is collected by questionnaire before any analysis and nothing in the pipeline
produces or alters it. What the pipeline *does* produce is the **stratum each accuracy is reported in**:
the four phenotypes are k-medoids++ clusters of a dissimilarity matrix built over all subjects, and
Table A1's four columns of per-phenotype hyperparameters show a separate model was fitted inside each
cluster.

That is a weaker objection than N0123's, and unlike N0123's it is repairable by a fold boundary. k-medoids
on a precomputed dissimilarity needs no embedding: a held-out subject is placed by its own DTW distances to
the training medoids, exactly, with nothing interpolated. The MDS the Methods also mention is only the
route to the coordinates k-means++ would have needed; bypassing it is what makes the step inductive. So the
honest corrected arm was built and measured rather than recorded as a structural dead end.

## The four fitted steps

**impute** and **scale** (both L2, E1), stated in one sentence:

> "All gait feature inputs were mean-imputed for any missing values and standardized (z-score
> normalization) before modeling." (2.5.1. Random Forest)

The imputation is not cosmetic: 31 cells are missing across 30 of the 148 subjects — 16 in Short FES-I and
15 in TUG time — and Short FES-I is the top-ranked feature for two of the four phenotypes in Table 5.

**phenotype** (L3, E1). The partition comes from all subjects, and it decides which training subjects each
held-out subject's own model was fitted on.

**tuning** (L6, E1):

> "the final model was refit on the entire dataset using the best hyperparameter combination (i.e., the one
> maximizing cross-validated F1)" (2.5.1)

The reported fold results are therefore the maximum over the grid on the very folds being reported, not an
out-of-sample estimate at a fixed configuration. `rba4.core` models this directly: "tuning" in the leaky
set scores each configuration over the whole cross-validation and keeps the best.

**Not leaks.** Per-stride feature extraction, the 4 Hz low-pass filter, the time normalisation of each
stride and the averaging of a subject's own strides all act within one subject. The DTW dissimilarity
between two subjects is likewise a function of those two subjects' own waveforms and their own age and
height; forming it fits nothing. What *is* fitted inside the phenotype step — the channel PCA basis, the
scale that puts the waveform and basic-data distances on one footing, and the medoids — moves with it.

**Noted but not separated.** The clustering configuration itself (PCA against t-SNE, four algorithms,
k ∈ {3,4,5}, waveforms with or without basic data) was chosen over all subjects, partly by the effect sizes
of fall-related gait parameters across the resulting clusters (2.3.4). Those parameters were chosen because
they are fall-associated, so the choice is outcome-adjacent even though no label was read. It is held fixed
at the published configuration in every condition, so A − B cannot see it in either direction.

## What would not reproduce

**The cohort is 148, not 146.** The paper "utilized data from the 146 participants recorded with the 104 Hz
custom IMU to ensure signal consistency" (2.1). The deposited table holds 163 participants: 153 on device
"CSIC" (the 104 Hz custom unit) and 10 on "Gaitup" (128 Hz). Five of the 153 are marked "No raw data" in
the Notes column and have no file in `_IMU/`. CSIC-with-raw-data gives exactly **148**, with 79 fallers and
69 non-fallers. Two subjects are unexplained — and so are six fallers, because Table 3's phenotype sizes
(39+34+40+33 = 146) and prevalences (56/68/48/27 %) imply 73 fallers, not 79. No exclusion rule appears
anywhere in the paper. Recorded as `METHOD_UNDERSPECIFIED`; no subset of 146 was chosen, since choosing one
would mean picking 146 of 148 to match a number.

**The phenotype partition does not reproduce.** The reconstruction gives clusters of 61/32/32/23 with fall
prevalences 0.64/0.78/0.43/0.16, against Table 3's 40/39/34/33 and 0.56/0.68/0.48/0.27. The same *kind* of
stratification appears — a slow, frail, fall-prone cluster and a fast, able, low-prevalence one, carrying
the gait, SPPB and TUG profiles of the paper's Cautious and Robust groups — but the four-way split is not
the paper's. The Methods fix the ingredients and their order but not the normalised stride length, the PCA
orientation, or how the waveform and basic-data dissimilarities were combined, and the published partition
is not deposited.

This is the central reproduction result: **Table 4's per-phenotype accuracies cannot be reproduced as
published values**, because the strata they are reported in cannot be rebuilt.

A smaller sign of the same thing: Table 1 defines Cadence per stride, which matches the deposited
`mean_Cadence` column (mean 124.9 steps/min here), but Table 3's reported cadences of 46.5–53.7 match the
whole-walk rate instead — total strides over total walking time, which averages 48.7 here. The paper is
internally inconsistent between its own definition and its own numbers. The feature set is identical in
every condition, so nothing in A − B turns on it.

## Which stratum answers to "Cautious", and how that was fixed

Mapping one partition onto another after the fact is the one place in this study where a setting could have
been quietly adjusted toward the published value, so the rule was fixed in code and applied on Table 3's
profile markers alone, with no accuracy consulted. Two independent orderings were computed:

- **by prevalence** — ascending fall prevalence of the all-sample partition, which is what the reported
  stratum index uses;
- **by profile** — a frailty score from Table 3's gait and physical-function markers only (slowest step
  speed, shortest stride, lowest SPPB, longest TUG), with no outcome information at all, since fall
  prevalence is close kin to the label.

Both pick the same cluster as the Cautious analogue and the same cluster as the Robust analogue
(`stratum_map.cautious_agrees` and `robust_agrees` are both true in `results.json`). The analogue is
claimed only because the two rules agree. The Cautious analogue is `phenotype_3`: n = 32, fall prevalence
0.781, against the paper's Cautious n = 34 at 0.68.

## Keeping A and B on the same subjects

Under B the phenotype of a subject is itself re-derived inside the fold, so reporting "the Cautious
accuracy" from each condition's own partition would compare different people and break the fairness rule.
Instead every condition's per-phenotype figure is taken over the subsets of the **published order's**
partition. The reported strata are then identical in every arm, while B's models are still trained and
routed on the in-fold partition — which is the difference being measured. All ten conditions evaluate the
same 148 subjects under the same folds, seeds, model, grid and search budget.

The asymmetry this creates should be stated plainly: "B's accuracy on the Cautious-analogue stratum" is the
accuracy on those same 32 subjects, not the accuracy of a Cautious model. Under B some of them are routed
to other phenotypes' models. That neither handicaps nor flatters B — it is exactly the quantity the audit
asks for, the effect of *where the partition was fitted*, held over a fixed group so the two arms are
paired on identical samples. The alternative compares different people.

## Results

Accuracy as the mean of the per-fold values, which is the paper's own statistic
("Classifier performance was evaluated by averaging the validation fold results", 2.5.1). 5 repetitions of
a stratified 5-fold, 25 folds in all.

| condition | all 148 | ph0 (Robust) | ph1 | ph2 | ph3 (Cautious) |
|---|---|---|---|---|---|
| **A** (published order) | 0.7193 | 0.7916 | 0.6590 | 0.7196 | **0.6801** |
| **B** (all steps in-fold) | 0.7138 | 0.7933 | 0.7161 | 0.6836 | **0.6634** |
| C_impute | 0.7193 | 0.7916 | 0.6590 | 0.7196 | 0.6801 |
| C_scale | 0.7193 | 0.7958 | 0.6656 | 0.7122 | 0.6901 |
| C_phenotype | 0.7341 | 0.8300 | 0.6991 | 0.7062 | 0.6811 |
| C_tuning | 0.7098 | 0.8105 | 0.6623 | 0.6938 | 0.6658 |
| K_impute | 0.7138 | 0.7933 | 0.6961 | 0.6867 | 0.6634 |
| K_scale | 0.7165 | 0.7983 | 0.7211 | 0.6842 | 0.6634 |
| K_phenotype | 0.7071 | 0.8105 | 0.6623 | 0.6875 | 0.6658 |
| K_tuning | 0.7354 | 0.8250 | 0.6961 | 0.7127 | 0.6868 |
| *majority-class rate* | *0.5338* | *0.8438* | *0.5652* | *0.6393* | *0.7812* |

Paired sample-level bootstrap, point estimate then 2.5th and 97.5th percentiles:

| contrast | Δ accuracy, all 148 | Δ accuracy, Cautious analogue |
|---|---|---|
| A − B | **+0.0054 [−0.0473, +0.0608]** | **+0.0125 [−0.0938, +0.1258]** |
| A − C_impute | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| A − C_scale | 0.0000 [−0.0270, +0.0270] | −0.0063 [−0.0625, 0.0000] |
| A − C_phenotype | −0.0149 [−0.0676, +0.0405] | 0.0000 [−0.1250, +0.1250] |
| A − C_tuning | +0.0095 [−0.0270, +0.0473] | +0.0125 [−0.0625, +0.0938] |

Interaction (A − B) − Σ(A − C_step) = +0.0108.

### Reproduction

A, the published order of operations, gives **0.6801** in the Cautious analogue against the published
**0.89** — a shortfall of **21.0 pp**, and 0.89 lies outside A's own 95 % interval for that stratum
[0.5312, 0.8438]. By plan §7 that is **not_reproduced**.

`no_published_value` was considered and rejected. It would apply only if the reconstruction had no stratum
answering to the paper's Cautious group; it has one, identified by two independent rules that agree, and
there is a published number to compare it against. The mismatch is a failure to reproduce a value, not an
absence of one.

The unstratified accuracy over all 148 subjects has **no published counterpart** — Table 4 has
per-phenotype rows only, and the one sentence gesturing at an overall figure gives no number ("In contrast
to the overall accuracy of the four models being nearly equivalent, their suitability differed depending on
the phenotype.", 3.3). It is used here as the best-powered, strictly sample-paired estimate of the audit's
question, but it cannot carry a reproduction verdict, and there is no second target whose A0 reproduces.

### Which step carries the effect

**None of them does, and the two the paper states carry exactly nothing.** Correcting the mean imputation
changes the out-of-fold predictions not at all — `A − C_impute` is 0.0000 with a degenerate interval,
because the 31 imputed cells move no prediction across a Random Forest's decision boundary. Correcting the
z-scoring is likewise 0.0000, because a Random Forest is invariant to monotone per-feature rescaling; the
leak is real and stated verbatim, and it is worth nothing.

The two steps that do move anything move in opposite directions and by less than the plan's 2 pp no-change
threshold. Confining the **tuning** to the folds costs 0.95 pp (`A − C_tuning` = +0.0095), the only
positive contribution of any size, and `K_tuning` — tuning leaking alone with everything else corrected —
is the highest condition in the table at 0.7354. Confining the **phenotype** step to the folds *raises*
accuracy by 1.49 pp (`A − C_phenotype` = −0.0149); `C_phenotype` at 0.7341 beats A, and `K_phenotype` at
0.7071 is near the bottom. The in-fold partition is not wildly different from the all-sample one — it
assigns 89.3 % of held-out subjects to the matched counterpart of their all-sample phenotype, with a mean
Jaccard of 0.838 over the four matched clusters — so refitting it inside the fold changes membership for
about one subject in ten, and those changes happen to help slightly.

Every interval contains zero.

### The finding that reframes the published number

In the two strata whose prevalence is most lopsided, **the classifier does worse than the trivial rule, in
the published order of operations as well as the corrected one.** The Cautious analogue is 78.1 % fallers,
so predicting "faller" for everyone scores 0.7812; A scores 0.6801 and B 0.6634. The Robust analogue is
84.4 % non-fallers; A scores 0.7916 and B 0.7933. A per-phenotype accuracy of 0.89 in a group that is 68 %
fallers stands about 11 pp above its own majority-class floor, and the honest reading of Table 4 is that
most of a per-phenotype accuracy is the prevalence of the phenotype. The paper does not claim otherwise —
it says explicitly that the metrics exist to weight the SHAP ranking — but a reader who takes 0.89 as
evidence of phenotype-specific predictability is reading more into it than the number supports.

## Verdict

**reproduction_verdict: not_reproduced.** 0.6801 against 0.89 is a 21.0 pp shortfall; the published value
lies outside A's interval.

**conclusion_verdict: Inconclusive**, by plan §9 applied from the top:

- *Not assessable* — no: the claim is recalculable. A profile-matched Cautious stratum exists, identified
  by two agreeing rules, and an accuracy for it is computable in every condition.
- *Inconclusive* — **yes, and both of its triggers fire independently.** A0 is `not_reproduced` (first
  trigger). And the Δ interval on the primary target is 21.96 pp wide — [−0.0938, +0.1258] on 32 subjects
  — which exceeds 20 pp and contains zero (second trigger). The verdict is over-determined rather than
  scraping in on one clause. On the better-powered unstratified metric the width trigger would *not* fire
  (interval 10.8 pp wide), so it is the small stratum that drives the second trigger; the first stands on
  its own regardless.
- The rule stops here. *Reversed*, *Attenuated* and *Maintained* are not reached.

Had A0 reproduced, the unstratified Δ of +0.55 pp [−0.0473, +0.0608] would have sat inside the §8
no-change band (|Δ| < 2 pp) and the verdict would have been *Maintained*. That is worth recording as what
the leak is actually worth here — close to nothing — but it is not the verdict, because the published
number could not be reproduced in the first place.

## What could not be done

- **The cohort of 146** — `METHOD_UNDERSPECIFIED`. 148 analysed; two subjects and six fallers unexplained.
- **The published phenotype partition** — `METHOD_UNDERSPECIFIED`. Not deposited and not derivable from the
  Methods; the four-way split does not reproduce, which is why the primary target is `not_reproduced`.
- **20 repetitions** — `COMPUTE`. 5 were run. One repetition is 10 conditions × 5 folds with a nested
  12-configuration search in five of the ten and a DTW dissimilarity matrix refitted for every distinct
  training set; it measured 525 s with the machine at load average 40 and the load reached 80 during the
  run, past the 10 minutes at which plan §6 permits reducing to 5.
- **Per-phenotype hyperparameter tuning** — the paper tuned each phenotype separately (Table A1); one
  configuration is shared by the four per-phenotype models here, with the same grid and budget in both
  arms. Recorded as an assumption (F3), not as a reason code, since the leak mechanism under audit is
  preserved.
- **The clustering-configuration choice** — held fixed at the published configuration in all conditions
  rather than re-selected inside each fold; recorded under `leakage.noted_not_audited`.
- **The other three classifiers** (XGBoost, Decision Tree, ANN) and the TUG threshold analysis of Table 6
  are not audited; the plan's §5 representative value is one per paper.
