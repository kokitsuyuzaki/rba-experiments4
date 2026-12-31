# N0419 — a perfect score on twelve arrays, and what is left of it

## The paper and the deposit

Four women who went on to develop preeclampsia and eight who did not, first-trimester chorionic villus
sampling tissue, HG-U133 Plus 2.0. GSE12767 holds exactly those twelve CEL files (GSM320282–GSM320293) and
the series matrix labels them Case 1–4 and Control 1–8, matching the paper's 4 and 8. The audited input is
therefore the probe-level, background-corrected PM intensities — 604,258 probes over 54,675 probe sets —
which is the matrix that exists *before* the first step under audit.

The reimplemented RMA agrees with `affy::rma()` run on all twelve arrays to a mean absolute difference of
**0.00285 log2 units** (max 0.112, Pearson 0.999998, only 83 of 54,675 probe sets with any difference above
0.05). The residual is median polish's stopping rule, which affy freezes per probe set at
`|1 − old/new| < 0.01` rather than running to convergence; the reimplementation copies that rule, and the
frozen out-of-sample extension reproduces the in-sample chip effect exactly.

## Three leaking steps, and how firmly each is established

**L2, RMA across all twelve arrays — E1.** The Results state it:

> "Robust Multi-array Average (RMA) normalization in RMA-BRB-Array Tools resulted in a coefficient of
> variation of 0.001."

RMA is by construction a multi-array procedure: the quantile reference is the average sorted intensity over
the arrays it is fitted on, and the probe affinities are the median-polish row effects over those same
arrays. Fitted once on all twelve, every held-out array has already contributed to the scale on which it is
then scored. (Per-array background correction is not a leak and is held fixed in every condition.)

**L6, the gene-count threshold read off the reporting loop — E1, and stated as a preference:**

> "The models with lowest achieved classification error (ACE) found at the highest threshold (smallest
> number of genes) were preferred."

The accuracy that is reported *is* the leave-one-out error curve that the threshold was chosen from. Note
the tie-breaking rule the sentence contains — among models with equal error, prefer the highest threshold —
which the reconstruction implements by sweeping the threshold grid in descending order.

**L1, the J5 screen over all twelve samples and their labels — E2.** This is the weakest of the three.
The Methods say only

> "Naïve Bayes prediction models were evaluated using leave-one-out cross-validation (LOOCV) in caGEDA with
> the J5 test used for feature selection (detailed in Supplement)."

Whether caGEDA re-ran the J5 screen inside each leave-one-out fold is not stated in the article, and the
supplement that would settle it is not served. The audit treats the screen as all-sample in condition A
because that is what the surrounding text describes — the 36 "genes of interest" of Table 2 are chosen from
the full twelve-array comparison, and the same J5 scores are what the prediction models are built on — but
the scope rests on inference, not on a sentence, and the per-step decomposition below is what tells the two
readings apart.

The J5 statistic itself was reimplemented from caGEDA's definition, signed, as
`(mean_case − mean_control) / mean_g |mean difference|`. Table 2 publishes the paper's own J5 score for each
of its 36 genes of interest, and against those 36 the reimplementation gives **Pearson 0.689, median ratio
1.044 and sign agreement 0.861** — the scale and the sign are right. The ranks are not expected to agree and
do not: 24 of the 36 fall in the reimplementation's top 200 and 15 in its top 36, because the published 36
are the *overlap* of the gene sets found with and without sample #147 —

> "The genes found to be differentially expressed with the most efficient test, whether #147 was included or
> excluded, were considered further."

— and not what any single |J5| cutoff over twelve arrays returns.

## What cannot be reproduced, and why it matters for the verdict

The paper reports two numbers:

> "The modeling that included #147 exhibited perfect accuracy, equaling sensitivity and specificity
> (SN=SP=ACC=1.0). The model with a J5 score of 8, which excluded #147, led to the lowest ACE for potential
> genomic biomarkers of preeclampsia with 90% accuracy."

The second requires knowing which of the twelve arrays is #147, and the deposit does not say. The GEO titles
are Case 1–4 and Control 1–8 with no internal identifiers, and the paper gives none. The best available
circumstantial match — GSM320292, a case, has the lowest mean inter-array correlation of the twelve at 0.983,
consistent with "QA/QC of sample #147 included many outliers" — is suggestive and not decisive, so the 90%
figure is recorded as not reproducible (`METHOD_UNDERSPECIFIED`) and the audit is run against the 1.00.

## What A, B and the decomposition show

Leave-one-out over twelve arrays is deterministic and naive Bayes is deterministic, so A0 and A are the same
run and one repetition is the plan's floor. Every number below is accuracy over the same twelve samples.

| condition | what leaks | accuracy | balanced accuracy | genes kept |
|---|---|---|---|---|
| **A = A0** | RMA, the J5 screen and the threshold | **0.8333** | 0.8125 | 5 (threshold 20, every fold) |
| C_rma | all but RMA | 0.8333 | 0.8125 | 5 |
| C_tuning | all but the threshold | 0.8333 | 0.8125 | 5 |
| C_j5 | all but the J5 screen | 0.6667 | 0.5625 | 52 (median) |
| K_j5 | only the J5 screen | 0.8333 | 0.8125 | 5 (median) |
| K_tuning | only the threshold | 0.8333 | 0.7500 | 59 (median) |
| K_rma | only RMA | 0.5833 | 0.5000 | 5 (median) |
| **B** | nothing | **0.5833** | 0.5000 | 13 (median, 3 to 141) |

**Delta A − B = 25.0 pp accuracy [0.0, 50.0]**, 31.3 pp balanced accuracy. Condition B's balanced accuracy is
exactly 0.5000 and its MCC exactly 0: with all three steps inside the fold, nothing at all is left. Eight of
the twelve arrays are controls, so always calling control scores 0.6667 — more than B does.

**The decomposition is the part worth keeping.** Correcting RMA alone costs nothing (0.0 pp [0.0, 0.0]).
Correcting the threshold choice alone costs nothing. Correcting the J5 screen alone costs 16.7 pp. Correcting
all three costs 25 pp, so the interaction is +8.3 pp — super-additive. Read from the other side it is
starker: **K_j5 alone and K_tuning alone each recover the whole of A from B.** With four cases and eight
controls, any one of the three paths carries the optimism by itself, and no single correction is sufficient.
This is the practical lesson of the study, and it is invisible in the headline delta.

## Reproduction, and why it says `reproduced`

A0's accuracy is 0.8333 with a sample-level bootstrap interval of **[0.5833, 1.0000]**. The point estimate is
16.7 pp from the published 1.00, which on its own would be `not_reproduced`; but the plan also calls a value
reproduced when P falls inside A0's 95% interval, and 1.00 is its upper end. That is not a loophole — a
bootstrap draw of twelve samples misses both of this reconstruction's two errors 11% of the time. **Ten of
twelve and twelve of twelve are the same number at this sample size.** The verdict is recorded as
`reproduced` with the point-estimate reading noted as a sensitivity; the conclusion verdict is the same
either way.

Two curves and one diagnostic say the rest:

- Sweeping **every gene count** from 1 to 1000 under the paper's own order of operations traces the whole
  curve its preferred model was read off, at a resolution the twelve-value threshold grid cannot reach. The
  best point anywhere on it is **0.9167 at seven genes**. No gene count reaches 1.00.
- **Resubstitution does.** Scoring the same model on the twelve samples it was fitted on gives exactly 1.00
  at the paper's own threshold of 8 (122 probe sets) and at 12 (27 probe sets). This is reported as a
  diagnostic and not as a claim about what the authors did, but it is the only estimate in this study that
  reaches the published figure.

## Conclusion: Inconclusive

By the plan's rule, applied in its order: the claim is recomputable; A0 is reproduced; and then the second
limb of the Inconclusive clause fires — the Delta's 95% interval is 50 pp wide and contains zero, where the
bar is 20 pp. The rule stops there.

The rule and a plain reading of the numbers disagree, and the rule is what is recorded. Someone looking at
0.8333 against 0.5833, at a corrected arm sitting exactly at chance, and at a best-achievable 0.9167 against
a published 1.00, would say the claim does not survive. **Inconclusive is still right, and it is not a
technicality: twelve arrays with four cases cannot tell a 25-point difference from no difference, and that
is the finding.** The paper's conclusion cannot be assessed on the data the paper deposited — not because
the audit fell short, but because the design was never large enough to carry a claim of perfect accuracy.

One thing should be said in the paper's favour, because it changes what this study is evidence of. The
perfect accuracy never reaches the abstract: the structured abstract reports the 36 differentially expressed
genes and the qRT-PCR verification, and says only that "Naïve Bayes prediction modeling and pathway analysis
were conducted". The Methods say in as many words that "the prediction modeling was conducted primarily to
further inform on feature selection ... and to provide a preliminary assessment", and the sentence before it
warns about optimism with leave-one-out on small sets. So the paper's headline claim is the gene list, not
the classifier, and the SN=SP=ACC=1.0 sits inside the Results as support for it.

What this audit shows is that the support is not there. The gene list cannot be re-derived from the deposit
(the 36 are the overlap of two sets, one of which needs an array the deposit does not identify), and the
accuracy that was offered as a preliminary assessment of the list is reachable only by resubstitution. A
reader should take the 36 genes as a hypothesis-generating list, which is close to what the authors asked
for, and should take the 1.00 as carrying no information at all.
