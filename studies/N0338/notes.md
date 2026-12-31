# N0338 — the honest paper, and the one step it left outside

## Why this one is in the audit at all

This paper does the hard part right, and says why:

> "Importantly, however, if the feature selection process is invoked on the whole dataset in one single step
> prior to training, it would result in a biased and overly optimistic estimate of the predictive
> performance. To avoid such a situation, the feature selection algorithm was executed within each training
> fold, thus repeated in its entirety 10 × 100 times."

That is the warning this whole audit exists to test, written by the authors themselves, and they acted on it.
The recursive feature elimination is inside the folds. There is no all-sample screen, no all-sample scaling,
no resampling before the split.

What is left outside is **how large the reported model is**:

> "In order to find the best classification model we then evaluated the classification accuracy of all
> possible classifiers as a function of the number of top-ranked features selected during training."

and the headline is the maximum of that function:

> "Among all classifiers, the best classification accuracy observed was 95.6% ± 4.5%, obtained by using
> SVM-RFE to select 48 features from the original feature space"

So **L6 alone, at evidence level E1**: the number of features is read off the same 10 × 100 cross-validation
that reports the accuracy. Condition A does that; condition B chooses the same number by a five-fold inner
cross-validation of each outer training set. Everything else — the scaling, the elimination, the classifier,
the folds, the seeds, the 168-value grid — is identical. Whatever separates them is the operating point and
nothing else, which is why this study is worth running even though the authors got the harder thing right.

The plan's queue asked for one extra thing here: report the whole accuracy-versus-feature-count curve rather
than only its maximum. `results.json` carries all 168 points of it, for SVM-RFE, for random selection in each
training fold, and for the Y-randomised chance arm, with sensitivity and specificity alongside.

## Rebuilding 168 features from raw gaze

The figshare deposit is the raw recordings — time, left x, left y, right x, right y at 50 Hz — with no
feature matrix, so the entire extraction had to be rebuilt from the Methods. The state machine is theirs:

> "A transient state is detected if the horizontal and vertical position is within a threshold distance of
> 0.5 degrees + signal noise (2.5 × RMS error of the last 25 samples) from the average of the samples in the
> current state. A fixation state is detected when the eyes have remained stable for at least 50 ms, and a
> saccade state when the eyes have moved beyond the threshold distance."

and so is the feature set: six parameters per event (duration, spanning distance, mean position, its standard
deviation, range, accumulated distance), parameters 2–6 on four signals (horizontal and vertical × version
and vergence), over four event types (progressive/regressive × fixation/saccade), each summarised by its mean
and standard deviation: 4 × (1 + 5 × 4) × 2 = **exactly 168**. The labels come from the deposit's own subject
code key — codes ending 1 or 2 are reading-disabled, 3 or 4 are controls — and give **97 HR and 88 LR, exactly
the paper's counts**.

Two implementation decisions are recorded as assumptions:

- **Saccade extent.** At 50 Hz a saccade occupies one to three samples, so the transit samples alone do not
  span it: a one-sample saccade has a spanning distance of zero and no direction at all. Each saccade event
  is therefore taken from the last sample of the preceding state through the first sample of the following
  one, which is the displacement between the two stable positions the saccade joins. Before this change the
  segmentation labelled 89 of every 105 saccades regressive, which is not a reading pattern; after it,
  roughly two in three are progressive.
- **The cost parameter** of the linear SVM is not stated and is scikit-learn's default, `C = 1`. A C of 0.1
  scores several points higher on this reconstruction, and choosing it on that basis is exactly the tuning
  toward a published value the plan forbids.

## The two things that keep this from being a like-for-like reproduction

**The unit of the deposited signal is not recorded.** The threshold is given in degrees of visual angle, but
the recordings carry bare numbers: a line of text spans about 240 units, successive fixation plateaus step by
16 to 20, and the sample-to-sample distance inside a plateau is about 1. Read as degrees — which is what
`prepare.py` does, and what every condition is built on — a text line would be 240 degrees wide and the
0.5-unit dispersion sits near the noise floor. `sensitivity_units.py` rebuilds all 168 features at four
readings of the threshold and reports the event counts and the accuracy curve for each (5 repetitions):

| dispersion | saccades/subject | regressive share | max accuracy | at k | accuracy at 168 |
|---|---|---|---|---|---|
| **0.5 (used)** | 109.1 | 0.398 | 0.8519 | 8 | 0.7968 |
| 2.0 | 94.1 | 0.390 | 0.8724 | 9 | 0.8043 |
| 5.0 | 75.2 | 0.389 | 0.8616 | 2 | 0.8238 |
| 10.0 | 57.1 | 0.406 | 0.9059 | 5 | 0.8259 |

This is a sensitivity and not a condition: no number from it feeds the A/B comparison or the verdict, because
the plan is explicit that an unstated setting takes its literal or default value and is recorded rather than
tuned. It is reported because it answers the obvious objection, and the answer is that **the unit does not
explain the gap**. A coarser threshold does raise accuracy and does bring the event counts toward
physiological values, but even at 10 units — where a subject makes 57 saccades in a 30-second passage — the
best accuracy is 0.906 against a published 0.956, and the regressive share stays at 0.39–0.41 throughout.
Whatever is missing from this reconstruction is not the scale of the dispersion threshold.

**Figure 1 shows a fifth state that the Methods do not define.** The caption reads "Light blue stripes
represent sweeping movements (most commonly return sweeps)", but the four-state list in the same paragraph —
distortions, transients, fixations, saccades — has no such state, and nothing says how a sweep is told from a
regressive saccade. This reconstruction has no sweep state, so return sweeps fall in with regressive
saccades, and the regressive share of saccades sits near 0.39 at every dispersion setting tried. Features
built on the regressive-saccade distribution are therefore contaminated by a category the paper separated
out, and that is the most likely single reason the reconstruction's curve sits below the published one.

**The published comparison arm is the diagnostic that settles where the gap is.** The paper reports that
random feature selection in each training fold reaches 95.3% ± 4.6% at 126 features — within half a point of
SVM-RFE's 95.6%. In other words the published signal is in the *features*, not in the selection. If the
reconstruction's random-selection arm also falls short of 95%, the shortfall belongs to the feature
extraction and not to anything this audit changes; and because A and B share that extraction exactly, the
delta stays interpretable whatever the reproduction verdict turns out to be.

## The result

The chance arm lands on the published number; both signal arms are low by the same amount:

| | published | here |
|---|---|---|
| SVM-RFE, best size | 95.6% at 48 features | **0.8572 at 6 features** |
| random selection in each fold, best size | 95.3% at 126 features | 0.8528 at 35 features |
| Y-randomised chance, averaged over sizes | 49.3% | **0.5030** |

The chance curve reproduces to 1.0 pp, so the protocol, the folds, the classifier and the label
randomisation are right. The gap between the two signal arms reproduces too — 0.4 pp here against the
paper's 0.3 pp — which is the paper's own finding that the signal is in the eye-movement features and
scarcely at all in the selection. What does not reproduce is the level, and a level that is 10 points low in
*both* signal arms while chance is exact can only come from the features themselves. The reproduction verdict
is `partial` (9.9 pp, by a tenth of a point).

**The audited comparison, on the same folds, seeds, grid and classifier:**

| condition | accuracy | balanced accuracy | sensitivity | specificity | features kept (median, IQR) |
|---|---|---|---|---|---|
| **A** operating point from the reporting CV | **0.8730** | 0.8728 | 0.868 | 0.877 | 7 (5–9) |
| **B** operating point from an inner CV | **0.8436** | 0.8429 | 0.829 | 0.857 | 6 (4–9) |

**Delta A − B = 2.95 pp accuracy [−2.2, 8.1]**, 2.99 pp balanced accuracy, over 100 repetitions of a 10-fold
stratified cross-validation — the paper's own repetition count, five times the plan's floor.

**Why it is small, and it is not because the leak is harmless.** The curve is flat near its top: seven of the
168 model sizes sit within 1 pp of the maximum and fifteen within 2 pp. A maximum taken over candidates that
barely differ cannot buy much. The same mechanism was worth 3.3 pp in N0350, where the choice ran over 196
candidate *models* rather than 168 sizes of one model. **L6's cost scales with how much the candidates really
differ** — which is a more useful statement than any single delta, and it is only visible because the plan
asked for the whole curve instead of its maximum.

Condition A is worth a note of its own. The paper's construction — the maximum over sizes of the
100-repetition mean — gives 0.8572. Condition A takes the maximum *within* each repetition and then averages,
and gives 0.8730, 1.6 pp higher. Both are the same leak; the second is the stricter reading, and it is the
one the delta uses, because A and B must choose their operating point on the same footing.

## Conclusion: Maintained

By the plan's rule applied in its order: A0 `partial` rather than `not_reproduced`, the Delta interval 10.3 pp
wide against a 20 pp bar, both arms far above the 0.524 majority-class rate, Delta below 5 pp with B keeping
92% of A's margin over chance.

What this study can and cannot say should be stated plainly. It **cannot** settle the paper's screening claim:
the features could not be rebuilt to the published level, and the most likely missing piece is a segmentation
state the paper's own figure names and its Methods omit. It **can** say that the one shortcut the authors did
leave in place is worth about three accuracy points here, that their warning about feature selection outside
the folds was acted on, and that their own random-selection control — whose *relationship* to SVM-RFE this
audit reproduces exactly — already told the reader that the selection was not where the signal lived.

この論文は難しいほうを正しくやっている。残ったのは報告点の選び方だけで、その代償は約3ポイントだった。
小さいからといって省いてよい手順ではない。
