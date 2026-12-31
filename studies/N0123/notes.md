# N0123 — the classifier predicts a function of its own input

## The claim

> "Therefore, we used the 5000 CpGs computed by MeDeCom as an input for a logistic regression analysis.
> Lasso regularization revealed 20 of these 5000 CpG sites to predict sample allocation to the less
> favorable cluster 1 or the favorable cluster 2 of the ICI cohort (figure 4F). By means of this classifier
> model, we achieved a cross-validated accuracy of 89.5% as well as an area under the curve of the receiver
> operating characteristic curve of 0.9664 in our cohort of melanoma stage IV patients under ICI treatment"
> (Results > LMC-based classifier allows for patient stratification into predictive clusters)

## The chain that makes the target

The paper states every link itself, and Figure 4A's caption states it again.

1. **varsel** — "The protocol selected the 5000 most variably methylated CpG sites across the samples as
   input to MeDeCom." (Methods > Reference-free MeDeCom analysis)
2. **MeDeCom** — kappa and lambda chosen by its own cross-validation error: "Overall, the cross-validation
   error pointed to selecting eight components (parameter k) and the regularization parameter λ as 0.001."
   Fitted on the combined cohort: "Based on our initial MeDeCom analysis which decomposes DNA methylation
   data of the total cohort into eight LMCs, we performed LMC proportion-based unsupervised hierarchical
   cluster analysis in the ICI cohort only".
3. **z-standardisation** — "LMC proportion values were standardized by subtracting the respective column
   mean and dividing by the column SD."
4. **Ward** — "Hierarchical cluster analysis was performed using Ward's minimum variance method." The two
   clusters that come out of step 4 **are the target**.
5. **the classifier** — "A patient classifier based on the 5000 most variable methylated CpGs selected for
   MeDeCom tumor deconvolution was developed for patient allocation to predictive LMC proportion-based
   clusters. … We employed nested 10-fold cross-validation to estimate model performance and the
   hyperparameter lambda simultaneously."

Step 5's **input** is step 1's **output**, and step 5's **target** is a deterministic transformation of that
same output. The quantity reported as "cross-validated accuracy" is therefore a measure of how closely an
L1-penalised logistic regression reproduces a fixed function of its own input vector. It is a measure of the
pipeline's internal consistency. It is not a measurement of the sentence the abstract draws from it — "DNA
methylation signatures of tumor tissue from cutaneous metastases are predictive for therapy response to
immune checkpoint inhibition" — and no choice of fold boundary can turn it into one, because with every step
refitted inside the fold the classifier is still predicting a function of its own input, merely one whose
parameters came from the training samples.

This is the finding. The leakage the paper's order of operations contains is real and is classified below,
but it is not what carries the number.

## What was rebuilt, and how faithfully

`prepare.py` takes the deposited beta values (866,895 CpGs x 65 samples; the GEO record describes them as
dasen-normalised) and reapplies the paper's probe filters, which the deposited matrix does not have:

| step | CpGs remaining |
|---|---|
| deposited | 866,895 |
| `cg` probes only (drops 2,932 `ch` and 59 `rs`) | 863,904 |
| present in the EPIC ilm10b4.hg19 annotation | 862,927 |
| not on chrX / chrY | 843,393 |
| no annotated SNP at the CpG or the single-base extension | 813,294 |
| no missing value across the 65 samples | 805,141 |

The cohort checks out: 65 samples from three centres (FFM 39, B 14, WUE 12), and **61** of them carry an
evaluable iRECIST response (DC 22, PD 39, UNK 4), matching Figure 4B's "Patients lost to iRECIST follow-up
(n=4, NA=not available)".

MeDeCom itself was built from source (v1.0.1, commit `e57e7d1`) into a private library, and the audit uses
the authors' own routines: `factorize.alternate` with exactly the arguments `runMeDeCom` passes for its
full-data fit, and — this is what makes an honest corrected arm possible at all — `factorize.regr`, which
for a held-out sample minimises ‖d − T a‖² over the probability simplex against a **fixed** T. That is a
genuine out-of-sample extension written by the method's own authors, not a substitute. On a synthetic check
it recovers in-sample proportions to 1.2 × 10⁻⁴.

### Three deviations, all recorded

- **The TCGA half is missing.** The 5000-CpG selection and the factorisation were run by the authors on the
  combined TCGA (396) + ICI (65) cohort. The UCSC Xena GDC hub returned HTTP 429 on every attempt over more
  than an hour, including a spaced retry loop, and directs bulk users to contact its team, which this audit
  does not do; the S3 origin refuses anonymous reads. Condition A therefore fits those two steps on the 65
  ICI samples alone. The direction of the error is known and is stated rather than glossed: with 396 extra
  samples permanently in the fitting set, dropping six ICI samples would perturb the selection and the
  factorisation **less**, so an ICI-only condition A **overstates** the feature-side leak. Since that leak
  measures as nothing even so, the conclusion is not sensitive to it. Reason code `DATA_LINK_DEAD`.
- **The target labels are not deposited** and had to be recomputed by rerunning the chain under audit. Reason
  code `LABEL_MISSING` for the published partition itself.
- **Two filters are underspecified**: the detection-p-value threshold (no per-probe detection p-values are
  deposited) and the cross-reactive probe list (reference 26 is not resolvable to a specific list). Both sit
  upstream of every condition and are identical in all of them, so they cannot move the A-versus-B contrast.
  Fidelity **F3**.

## Does it reproduce?

| | published | here |
|---|---|---|
| accuracy | 0.895 | **0.9292** pooled, 0.9305 as the mean of per-fold values |
| AUROC | 0.9664 | 0.9896 |
| CpGs retained by the Lasso | 20 | 111.6 mean, 78 median |

Accuracy is 3.4 pp from the published value — **reproduced** by the plan's §7 rule (≤ 5 pp), and AUROC is
2.3 pp away.

And now the part that matters. **The reproduction succeeds against a partition that has nothing to do with
ICI response.** My reconstructed clusters are 13 and 52 samples, and the response is distributed across them
almost exactly evenly:

| reconstructed cluster | n | DC | PD | UNK |
|---|---|---|---|---|
| smaller | 13 | 4 | 7 | 2 |
| larger | 52 | 18 | 32 | 2 |

(Numbered here by size rather than 1 and 2, to avoid implying any correspondence with the paper's own cluster
1 and cluster 2.) Of the patients with an evaluable response, 4 of 11 in the smaller cluster and 18 of 50 in
the larger are disease control — 36% in each. The paper's clusters, by contrast, showed "an enrichment of
patients with DC in cluster 2". So the two partitions are different objects, derived from two different
5000-CpG sets, and each is recovered at about 90% accuracy from the CpG set it came from. The reported
accuracy is insensitive to *which* partition of the LMC space is being recovered, which is what one expects
of a quantity that measures self-consistency and not prediction.

The partition is not noisy, either: across three independent MeDeCom restarts (different random seeds, 10
restarts each) the 13/52 split is recovered identically, adjusted Rand index 1.000. The target is a
*deterministic, reproducible* function of the 5000 CpGs. The published 20-CpG signature is not reproduced
(median 58 under a `lambda.1se`-style rule, 78 under the accuracy-maximising rule), while the accuracy is —
one more sign that the number does not depend on the specifics.

## The leakage, classified

- **L2** — the 5000 most variably methylated CpGs are ranked over every sample, and the z-standardisation
  that precedes the clustering uses the column mean and SD of every sample.
- **L3** — the MeDeCom components and the Ward clustering that define the target are fitted on every sample.
- **L4** — kappa = 8 and lambda = 0.001 come from MeDeCom's own cross-validation error over all samples.
  Held fixed at the published values in every condition, as the plan directs when the paper fixes a
  parameter, so this path is recorded but not separated.

Evidence level **E1**: the paper states the order of operations itself, in the Methods and again in the
Figure 4A caption.

Not leakage: dasen acts within an array; the probe filters are per-array or by fixed annotation; LUMP and
MethylCIBERSORT use fixed external references and are not part of the classifier; and the nested
cross-validation of the Lasso's lambda is properly nested as described — the circularity is upstream of it.

## What the correction changes

There are exactly two paths to move, so the plan's `C_<step>` and `K_<step>` conditions coincide pairwise.
Ten outer folds, five repetitions, identical folds, model, penalty grid and search budget in every cell.

| condition | what is confined to the fold | accuracy | balanced acc. | AUROC | non-zero CpGs |
|---|---|---|---|---|---|
| **A** | nothing (the paper's order) | 0.9292 | 0.8404 | 0.9896 | 111.6 |
| **C_varsel** (= K_label) | the 5000-CpG selection only | 0.9323 | 0.8365 | 0.9920 | 102.0 |
| **C_label** (= K_varsel) | the target's chain only | 0.8338 | 0.7718 | 0.8865 | 120.5 |
| **B** | everything | 0.8738 | 0.8011 | 0.9283 | 91.9 |
| D | — (majority class) | 0.8000 | 0.5000 | 0.5000 | — |
| D_permuted | — (random label, same 13/52 marginal) | 0.7969 | 0.4981 | 0.2621 | — |

As the mean of per-fold accuracies rather than pooled: A 0.9305, C_varsel 0.9324, C_label 0.8386, B 0.8752.

Sample-level paired bootstrap, point estimate then the 2.5th and 97.5th percentiles:

| contrast | accuracy | AUROC |
|---|---|---|
| A − C_varsel | −0.0031 [−0.0615, 0.0462] | −0.0024 [−0.0240, 0.0164] |
| A − C_label | +0.0954 [−0.0158, 0.2154] | +0.1031 [0.0200, 0.2173] |
| A − B | +0.0554 [−0.0615, 0.2000] | +0.0613 [−0.0032, 0.1600] |

Interaction on accuracy, (A − B) − Σ(A − C_i) = −0.0369: sub-additive.

Four things follow.

**1. The leak the paper states is worth nothing.** Confining the 5000-most-variable-CpG selection to the
training fold moves accuracy by −0.3 pp, inside the plan's ±2 pp no-change band, with an interval straddling
zero; AUROC moves by −0.2 pp. It is, if anything, very slightly *better* corrected. The reason is visible in
the selections themselves: the in-fold and all-sample sets of 5000 overlap with a Jaccard index of 0.8339
(range 0.7947–0.8755 over the 50 folds). Dropping six or seven of 65 samples barely perturbs a variance
ranking over 805,141 CpGs.

**2. All of the movement is in the target, and it is not a correction.** When the MeDeCom–standardise–Ward
chain is refitted inside the fold, the *label itself changes*: the in-fold cluster id agrees with the
published all-sample id on **77.4%** of held-out samples (per-fold range 14.3%–100%) and on 76.2% of all
samples (50.8%–98.5%). A and B are therefore not scoring the same target, and A − B is not a like-for-like
delta. The plan's verdict rule is still applied to it below, as the plan requires, but the number should be
read as "the published arrangement against the best honest arrangement", not as "the same quantity, leak
removed".

**3. The circularity survives the correction, as it must.** Even with every step inside the fold, condition
B reaches balanced accuracy 0.8011 and AUROC 0.9283, against 0.4981 and 0.2621 for a permuted label and
0.5000 for the majority baseline. That is the structural point in numbers: refitting the chain on training
samples yields a target that is still a deterministic function of the input vector, so a linear model on
that input still recovers it. Moving the fold boundary changes *which* function, not the fact that the
target is one.

**4. The permuted control is what makes the rest readable.** Accuracy on a 13/52 split is dominated by the
marginal, and a majority-class classifier already scores 0.8000. Give the classifier a label with the same
marginal and no relation to the methylation and it lands exactly there — 0.7969, balanced accuracy 0.4981.
So condition A's 0.9292 is not an artefact of imbalance; it is the recovery of a function of the input.
(Its AUROC of 0.2621 should be read only as "no signal": fitting 5000 features to 58 permuted training
labels overfits the permutation, and out-of-fold scores then tend to run against the held-out permuted
labels. Balanced accuracy 0.4981 is the interpretable number for that row.)

## The outcome the clusters are claimed to stand for

The paper's case is that these clusters matter because they separate radiological response. That is an
externally measured label, deposited with the series, and it makes a well-posed prediction task on the 61
patients with iRECIST follow-up. Secondary, and reported as secondary — it is not the paper's primary claim.

| condition | accuracy | balanced acc. | AUROC | MCC |
|---|---|---|---|---|
| A | 0.6197 | 0.5163 | 0.5258 | 0.0416 |
| B | 0.6098 | 0.4987 | 0.5037 | 0.0055 |

Majority class 0.6393. **Both arms fall below the majority-class rate and sit at chance discrimination**
(A − B accuracy +0.0098 [−0.0984, 0.0820]). The same 5000 CpGs that recover the pipeline's own partition at
AUROC 0.99 carry no usable information about the response that partition is said to predict.

The paper says so itself, in the Results it then moves past:

> "Using PCA neither BRAF/NRAS mutational status, brain metastases status, nor radiological response status
> showed a clear association to the principal components … Accordingly, differential methylation analysis
> did not reveal major differentially methylated CpGs … This emphasizes that there is no global DNA
> methylation state associated with any of the available clinicopathological sample annotations."
> (Results > Global DNA methylation analysis does not decipher distinct signatures for melanoma subgroups)

## Verdicts

**Reproduction: `reproduced`.** Condition A gives accuracy 0.9292 against the published 0.895 — 3.4 pp, inside
the plan's §7 5 pp band — and AUROC 0.9896 against 0.9664. Nothing was tuned toward either; the gap is
reported, not closed. The caveat belongs in the same breath: the target is a reconstruction, and it is a
*different* partition from the authors' (mine shows no DC enrichment, theirs does). That the published number
reproduces anyway is evidence for the finding, not against it.

**Conclusion: `Inconclusive`,** by docs/analysis_plan.md §9 applied from the top:

- *Not assessable* — no. The claim is a metric value for a named task and it was recomputed.
- *Inconclusive* — **yes, and this is where the rule stops.** A0 is `reproduced`, so not on that ground; but
  the A − B accuracy interval is [−0.0615, 0.2000], **26.2 pp wide and containing zero**. With 65 samples,
  13 of them in the minority cluster, and five repetitions, the design cannot resolve a difference of this
  size. The rule returns Inconclusive and the later rules are not reached.
- *Reversed*, *Attenuated*, *Maintained* — not reached. For the record of what they would have given, from
  `chance.json`: on the primary metric **Reversed would have fired** — A's accuracy interval is
  [0.8462, 0.9846], whose lower bound clears the 0.8000 majority-class rate, while B's is [0.7538, 0.9538],
  which contains it. On balanced accuracy it would not, because B's interval [0.6361, 0.9289] excludes 0.5.
  And A − B accuracy of +5.5 pp would separately have crossed the 5 pp Attenuated threshold. Three rules,
  three different answers — which is itself a fair measure of how little the verdict mechanics are worth here
  beside the structural finding.

**Neither verdict is the result.** The result is that the quantity under audit is not a prediction
measurement. A reproduction verdict of `reproduced` says the arithmetic checks out; an `Inconclusive` says
this cohort is too small to say what the correction did. Both are true and neither touches the finding, which
is that the classifier's target is computed from the classifier's input, that this holds in every condition,
and that the external outcome the whole construction is offered as a surrogate for is predicted at chance.
"Inconclusive" must not be read as "the leak might have been harmless"; the honest summary is that there was
never a prediction claim here to damage.

## The tests

`tests/test_N0123.py` holds eight tests. The load-bearing ones hand an in-fold step a matrix whose held-out
columns are then destroyed and require its output to be unchanged, each paired with an assertion that the
all-sample version of the same step *does* move under that perturbation, so a step that merely ignored its
input could not pass. They cover the selection, the standardisation parameters, the training clustering and
its centroids, and the cluster-orientation rule; a further two pin the condition grid to the plan's
definitions of `A`, `B` and `C_<step>`.

The leak test was checked by mutation: changing `top_variable` to rank variance over all samples instead of
the training rows — exactly the leak under audit — makes
`test_in_fold_selection_ignores_held_out_samples` fail, while the other seven still pass.

## What could not be done

| reason code | what |
|---|---|
| `DATA_LINK_DEAD` | TCGA-SKCM 450k methylation, the 396-sample half of the combined cohort. HTTP 429 from both UCSC Xena hosts on four attempts across more than an hour; 403 from the S3 origin. Its message directs bulk users to contact the Xena team, which this audit does not do. Condition A fits the selection and the factorisation on the 65 ICI samples alone, which **overstates** the feature-side leak — and that leak measures as nothing even so. |
| `LABEL_MISSING` | the published cluster assignments are not deposited; the target had to be recomputed by rerunning the chain under audit, and the resulting partition is demonstrably not the authors' |
| `COMPUTE` | 5 repetitions rather than the plan's 20. One repetition needs 20 MeDeCom fits of 5000 CpGs by ~58 samples at kappa = 8 with 10 restarts, about 81 s each, so a repetition runs past the plan's 10-minute threshold; 103 fits took about 80 minutes across two R processes. This is the direct cause of the wide A − B interval and so of the Inconclusive verdict. |
| `METHOD_UNDERSPECIFIED` | the detection-p-value threshold (no per-probe detection p-values are deposited) and the cross-reactive probe list (reference 26 is not resolvable to a specific list). Both are upstream of and identical in every condition. |
| — | the published 20-CpG signature is not reproduced: 78 non-zero coefficients under the accuracy-maximising penalty, 58 under a `lambda.1se`-style rule, which changes accuracy by 0.3 pp (0.9262 vs 0.9292). The paper does not say which rule selected its lambda. |

No condition D beyond the majority-class and permuted-label baselines: the deposited covariates (sex, age,
BRAF/NRAS, brain metastasis, biopsy timing) are not inputs to the published classifier, and a covariate
baseline for a cluster-membership target would not be interpretable.

