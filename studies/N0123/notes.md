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

| cluster | n | DC | PD | UNK |
|---|---|---|---|---|
| 1 | 13 | 4 | 7 | 2 |
| 2 | 52 | 18 | 32 | 2 |

36% DC in each. The paper's clusters, by contrast, showed "an enrichment of patients with DC in cluster 2".
So the two partitions are different objects — and both are predicted at about 90% accuracy from the same
5000 CpGs. The reported accuracy is insensitive to *which* partition of the LMC space is used, which is what
one expects of a quantity that measures self-consistency and not prediction.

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
