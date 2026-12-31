# N0453 — the leak is not in the preprocessing, it is the evaluation split

doi:10.1155/2019/7294582, *Journal of Healthcare Engineering* 2019:7294582. K-means clustering-based
undersampling plus boosted C5.0, on the two UCI Wisconsin breast-cancer datasets.

Most of this audit measures additive leaks: a step was fitted on everything, move it inside the split and the
number comes down while the evaluation stays where it was. This paper is the other kind, and saying so is the
finding.

## What the method is

> "The clustering-based undersampling method is employed to select the border samples in the majority and
> minority classes."

> "Finally, the sample whose distance to the central point is greater than the cluster average distance is
> merged, resulting in a modified balanced data set. **The remaining samples are used as the testing subset.**"

K-means is fitted on every sample. Each sample's distance to its centroid is compared with the clusters'
average distance. The far ones become the training set. The near ones become the test set. There is no
resampling, no repetition, and no sample that was held out before the selection ran — every test sample was
placed in the test set by a procedure fitted on itself and on every sample it is scored against.

So the usual repair is not available. Moving the selection inside a fold does not correct the published
number, because the published number is not a cross-validated score at all. Nothing additive was done to a
fixed evaluation; the evaluation *is* the thing that was done. **This is a substitutive leak, not an additive
one**, and that is a result rather than a failure to produce one.

## What that split actually contains

Measured on the deposited data with the paper's own η, the reading the paper's prose requires (border samples
train, one average per cluster, k = 2 "for binary-class datasets"):

| dataset | η | training set | test set |
|---|---|---|---|
| Wbcd (569 × 30) | 0.25 | 504 samples, 200 cancer | **65 samples, 12 cancer** |
| Bcwo (683 × 9) | 1.0 | 248–249 samples, **129 cancer / 119 benign** | 434–435 samples, 110 cancer |

Two things follow. On Bcwo the method does what it claims — a genuinely balanced training set out of a 35:65
dataset. On Wbcd it hands the evaluation an 18 % positive rate drawn from a 37 % dataset, so the method
advertised as a cure for class imbalance *creates* class imbalance in the place where it is measured. And the
Wbcd partition came out identical at seeds 0, 1 and 2, so the published Wbcd row is a single number over a
single 65-sample split, not an average over anything. A paper whose central claim is the stability of MCC
under class imbalance reports it from one draw.

## The reading of the rule, and why it is not a free choice

The paper contradicts itself twice about its own selection rule, and neither contradiction is resolvable from
the text.

1. The prose keeps the **far** samples — and so does the stated purpose, since "the border samples are the most
   informative ones" — but Step 6 of Algorithm 1 writes it the other way:
   > "Step 6: create the final training data set 〈 X ′〉, by appending the point x i to X ′ if J ( c k )≺ ηd avg ."
   which keeps the interior.
2. The prose says "the cluster average distance", one value per cluster; Equation (2) sums over all clusters
   and divides by N, one value overall.

Four readings were enumerated and scored at six values of η before any condition was run. None reproduces the
published Wbcd row exactly. The reading used here is the prose's, because it is the one the paper's own
argument requires, and **the evidence that it is right is Bcwo**: on the paper's own split at η = 1.0, boosted
C5.0 with the paper's 10 trials gives accuracy 0.9747, MCC 0.9361, sensitivity 0.9909 and specificity 0.9691
against the published 0.975, 0.936, 0.991 and 0.969 — all four figures to three decimals. That is not a
reading that was tuned to fit; it is the reading that fits.

Wbcd does not close the same way. Its published row is reproduced *arithmetically* by TP = 15, FN = 1,
TN = 39, FP = 0, which gives accuracy 0.9818, MCC 0.9560, G-mean 0.9682 and "AUC" 0.96875 — every figure in
the row, so the row is internally consistent — and implies a 55-sample test set with 16 positives, where this
reading gives 65 with 12. The remaining difference between 55 and 65 is not accounted for, and is recorded as
`METHOD_UNDERSPECIFIED` rather than closed by searching η.

(The paper's "AUC" is (sensitivity + specificity) / 2 from hard predictions, not an area under a curve. The
primary metric tracked here is MCC, which the abstract names first.)

## What can still be measured, and what it is

Two same-sample pairs, both under stratified 10-fold cross-validation over all samples, 20 seeds, with the
boosted C5.0 classifier and the paper's 10 boosting trials held identical:

- **A versus B** — the border rule fitted on all samples (A) or inside each training fold (B), with the rule
  used as the paper intends it, to *reduce* the training set. This isolates the only additive part of the
  leak, the scope of the rule's own fit, and it is small by construction: in this pair the rule no longer
  chooses who is evaluated, only who is trained on.
- **A_smote versus B_smote** — the paper's own comparator, SMOTE-Boosted C5.0, which by the authors'
  description oversamples before cross-validating ("we first generate data by SMOTE and then classify the
  samples by boosted C5.0 algorithms based on the 10 fold-cross validation sample selection method"). This is
  an ordinary additive L5, and it is the pair that decides whether the paper's ranking claim survives, since
  the claim is comparative: "our proposed hybrid method outperforms most of the competitive algorithms in
  terms of Matthews' correlation coefficient (MCC) and accuracy indices".

Condition A0 and A0_refit are reported on the paper's own constructed split and are **never** differenced
against B. A0_refit carries a caveat of its own: re-estimating the border rule on the training part of the
paper's split applies the same rule a second time, shrinking Bcwo's training set from 249 to 91 and MCC to
0.774 — which measures the rule's compounding, not a correction.

## What came out

Twenty repetitions of stratified 10-fold cross-validation over all samples, boosted C5.0 with the paper's 10
trials, identical in every arm. MCC, the metric the abstract names first:

| condition | Wbcd | Bcwo | what it is |
|---|---|---|---|
| A0 | 0.8978 | **0.9361** | the paper's own constructed split (published 0.956 / 0.936) |
| A0_refit | 0.8978 | 0.7741 | the rule re-estimated inside the paper's own training set |
| A | 0.9048 | 0.9262 | the border rule fitted on all samples |
| B | 0.9048 | 0.9300 | the border rule fitted inside each training fold |
| A_smote | 0.9227 | 0.9352 | the paper's own comparator, SMOTE before the split |
| B_smote | 0.9141 | 0.9284 | the same comparator with SMOTE inside the fold |
| D | 0.9201 | 0.9237 | boosted C5.0 alone, no resampling at all |

Three things, and none of them is the one the audit usually finds.

**A − B is zero on Wbcd (0.9048 against 0.9048, 95% CI −3.63 to +3.35 points) and −0.38 points on Bcwo
(0.9262 against 0.9300, −2.53 to +1.37).** Correcting
the fit scope of the selection changes nothing, and on Bcwo it makes the result very slightly better. That is
the substitutive claim coming out in numbers: once the rule is no longer allowed to choose who is evaluated,
whether it was fitted on everything or on the training fold is of no consequence. A paper of this kind cannot
be corrected by moving a step; it has to be evaluated differently.

**Bcwo's published figures reproduce exactly and Wbcd's do not.** A0 on Bcwo gives MCC 0.9361 and accuracy
0.9747 against the published 0.936 and 0.975. A0 on Wbcd gives 0.8978 against 0.956, 5.8 points short — and
the Wbcd partition is seed-invariant, so there is no averaging to appeal to. The Wbcd row is internally
consistent at TP = 15, FN = 1, TN = 39, FP = 0, which is one error in 55 samples; this reading's partition has
65 samples and 12 positives. So what is reproduced for Wbcd is the *method*, and what is not is the particular
small split the published row was read off.

**The paper's comparative claim does not hold on either dataset.** The Discussion says "A comparison between
using K-Boosted C5.0 and SMOTE-Boosted C5.0 over small-scale datasets shows that the proposed clustering-based
undersampling method is better than SMOTE." On the same samples, the same folds, the same seeds and the same
classifier, SMOTE is better: 0.9227 against 0.9048 on Wbcd and 0.9352 against 0.9262 on Bcwo under condition A,
and 0.9141 against 0.9048 on Wbcd under condition B. On Wbcd, plain boosted C5.0 with no resampling at all
(0.9201) also beats the proposed method. The intervals are wide — A − A_smote is −1.79 points (−6.18 to
+2.20) on Wbcd and −0.90 (−3.74 to +2.06) on Bcwo — so what this establishes is that the claimed advantage is
absent rather than that a disadvantage is proven. Either way it is a failure of the claim *under A*: it is not
something the correction did, and it is reported as a reproduction result rather than as a correction effect.

## The diagnostic that says what the split is worth

Condition D's out-of-fold predictions — an honest model, trained without the rule at all — are scored
separately on the samples the rule would have called interior (its test set) and on those it would have called
border (its training set). If the published figure is high because the interior is easy, that shows up as a
gap between the two, measured by a model that never saw the rule. Unlike A − B it does not pretend to be a
correction effect, and it is the only honest measurement of the substitutive part available.

| dataset | interior (the paper's test set) | border (its training set) | gap |
|---|---|---|---|
| Wbcd | MCC 0.9040 | 0.9199 | **−1.6 points** |
| Bcwo | MCC 0.9481 | 0.8811 | **+6.7 points** |

The two datasets answer differently, and both answers are informative.

On **Bcwo the rule hands the evaluation the easier half**, by 6.7 points of MCC as judged by a model that never
saw it. That is why A0 reproduces the published 0.936 exactly while an honest 10-fold cross-validation of the
same method on the same data gives 0.9300. The published figure is only 0.6 points above the honest one even
though the easiness gap is 6.7, and the reason is that the two effects pull against each other: the rule's own
training set is 248 samples where ten-fold cross-validation trains on about 615. The leak buys an easier test
set and pays for it with a smaller training set, and on this dataset the two nearly cancel.

On **Wbcd the interior is 1.6 points harder**, not easier. So there the substitutive leak confers no easiness
advantage at all, and the 5.8 points between the published 0.956 and this audit's 0.8978 are not an easiness
effect — they are the variance of a single 65-sample draw. One error more or less in 55 to 65 samples moves MCC
by three to six points, and the paper reports one such draw with no repetition. **The damage a substitutive
leak does is not always bias; here it is variance, dressed as a point estimate.** That distinction would have
been invisible without running both directions of the diagnostic, and it is the reason the diagnostic was run
rather than assumed.

## Verdict

**Partial** reproduction on the primary (Wbcd) arm and **reproduced** on Bcwo; **Maintained** on both. The
clause is recorded in `meta.yaml` under `conclusion_rule`, and it is worth stating what it does and does not
say. The rule reaches Maintained because the correction changed nothing — Delta is 0.0000 on Wbcd and −0.0038
on Bcwo — and it changed nothing because there was nothing additive to remove. The Reversed clause does not
fire either, because it asks whether the proposed method is best under A and overtaken under B, and here the
comparator wins under A already. So the rule and the reading disagree: by the rule this paper is Maintained,
while on the reading the paper's comparative claim does not hold on either dataset. Per requirement 7 the rule
is applied and the disagreement is recorded; the plan is not amended to fit the case.

## 正しい手順

The honest form of this method is not hard to write: fit the clustering inside each training fold, undersample
the training fold with it, and evaluate on a test fold that was held out first. That is condition B, and it
costs the authors nothing they claimed — their argument is about what undersampling does to a *classifier*,
and that argument survives being tested on samples chosen before the clustering ran. What does not survive is
reporting one 65-sample split as the method's accuracy.
