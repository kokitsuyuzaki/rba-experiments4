# N0209 — An interpretable machine learning pipeline based on transcriptomics predicts phenotypes of lupus patients

*iScience* 26:108042 (2023), doi:10.1016/j.isci.2023.108042, PMC10582499. No code is released
(CODE_MISSING: STAR Methods has a "Resource availability" section with a lead contact and a materials
statement, but no data-and-code-availability entry and no repository, Zenodo or DOI link anywhere in the text).

## Verdict in one line

The leak is exactly as described (ComBat on all 943 merged samples before the 70/30 split, L2, E1), the
published 0.979 reproduces to 0.9698, and **moving ComBat inside the split changes the AUC by −0.5 pp
(95% paired bootstrap −1.78 to +0.19 pp)** — i.e. no change, and if anything the leak slightly *hurt*.
Conclusion: **Maintained**.

## The cohort: verified, 941 of the published 943

The brief asked for this to be settled before running. Table S2A of the supplement
(`mmc3.xlsx`, obtained from `https://ars.els-cdn.com/content/image/1-s2.0-S2589004223021193-mmc3.xlsx` after
resolving the Elsevier PII through Crossref; Europe PMC and PMC both refused the file) lists nine batches
totalling 765 SLE and 178 CTL = 943. Eight of the nine reconcile **exactly** against fields deposited in GEO:

| batch | platform | Table S2A SLE/CTL | reconstruction rule | result |
|---|---|---|---|---|
| GSE110174 | GPL13158 | 144 / 10 | `group: SLE` / `group: control` | exact |
| GSE39088 | GPL570 | 20 / 46 | SLE ∧ `treatment: placebo`; controls by the "healthy individual, no treatment" description | exact |
| GSE61635 | GPL570 | 64 / 30 | SLE ∧ title ending `V1`; `diagnosis: healthy` | exact |
| GSE45291 | GPL13158 | 292 / 20 | `disease: SLE…` / `disease: Control` | exact |
| GSE185047 | GPL570 | 87 / 10 | `diagnosis: SLE` ∧ `treatment: PBO` ∧ `time point: Dose 1 on Week 0`; `diagnosis: Healthy` | exact |
| GSE29536 b1 | GPL6102 | 16 / 11 | `gxbdataset: P2 LUPUS - ALR (27)` | exact |
| GSE29536 b2 | GPL6102 | 80 / 14 | `gxbdataset: P2 LUPUS - ALR (94)` | exact |
| GSE22098 | GPL6947 | 28 / 17 | `illness: ASLE`; `healthy control: ASLE` | exact |
| GSE72326 | GPL10558 | 34 / 20 | controls exact; SLE ∧ `ever renal: N` gives **32** | **2 short** |

The GSE72326 rule follows the paper's own sentence — "When we had information on nephritis, we excluded
nephritis patients from the SLE vs. CTL model" — and `ever renal` is the only field in that series that
encodes it. No other candidate comes near 34 (`renal: N` gives 93, `kidney biopsy: N` gives 130, the V1 visit
alone gives 58). So **941 of the 943 samples are established** (763 SLE, 178 CTL); the two missing are SLE
arrays from GSE72326 whose selection the paper does not specify. Recorded, not guessed at. The machine-readable
check is `/data/rba4/processed/N0209/cohort_check.tsv` and `results.json:cohort_check`.

Two further corroborations that the reconstruction is the right one:

* the merge yields **12,726** shared gene symbols against the paper's 13,111;
* the union of the published final feature sets (IFN, TNF induced genes, Mito Large Ribo in Table S1 =
  211 unique symbols) leaves **186** present in the merged matrix against the paper's **189** — so the
  paper's "189 genes" is indeed the Table S1 union intersected with the merged matrix, not a separate list.
  Table S1 is written out as `studies/N0209/table_s1_gene_sets.tsv` (1339 rows, 46 gene sets; mmc2.xlsx
  sha256 `ebd165387f6ae56c7ed6b8dbb9c1c2a042c944c6919505427d273a76cbd30261`).

## The leak

**L2, evidence level E1.** STAR Methods > Data pre-processing:

> We merged the datasets by gene symbol. To adjust for batch effects, we used the ComBat method from the sva
> package on the merged dataset. We then split the data into train (70%) and test (30%) sets with class
> stratification.

and Results:

> We split the merged, batch-corrected dataset into train (70%) and test (30%) sets and standardized the
> train and test sets.

One fitted step spans the split: the ComBat location and scale parameters of every batch are estimated from
that batch's training *and* test samples.

### What is explicitly *not* a leak in this paper

The paper is unusually careful elsewhere, and the audit records that rather than inflating the charge:

* standardisation is train-fitted, with the formula spelled out — "We standardized the test set based on the
  mean and the standard deviation of the train set";
* SGFI feature-group selection runs on the train set only — "we employed the SGFI algorithm implemented in R
  on the train set";
* the C/γ tuning, the classification-threshold search and the 10-fold cross-validation that picks the
  gene-set combination are all described as being done on the train set.

### A second L2 path, recorded but not assessable

Every series is quantile-normalised independently before the merge — RMA for the Affymetrix series, `neqc()`
for the Illumina ones — and each series' train and test samples go through that normalisation together. That
is a second L2 path. It cannot be moved inside the fold here, because the deposited series matrices are
already normalised by the original submitters, so the input to that step is not retrievable without
re-processing nine batches of CEL/IDAT files. Recorded in `meta.yaml` under
`leakage.second_path_not_assessable`.

## Design of the conditions

| | |
|---|---|
| outer split | stratified holdout, 70/30, 20 repetitions (plan §6; one repetition is ~3 minutes) |
| features | the published winner — IFN + TNF induced genes + Mito Large Ribo, 186 of 189 genes — fixed in every condition, because the paper chose it on the train set |
| ComBat | fitted on all 12,726 merged genes, as in the paper, with the published gene set taken afterwards (the empirical-Bayes shrinkage pools across genes, so subsetting first would be a different estimator) |
| standardisation | train-fitted z-score in every condition |
| model | `SVC(kernel="rbf")`, C ∈ {2⁻⁵, 1, 2⁵, 2¹⁰, 2¹⁵} and γ ∈ {10⁻⁴, 10⁻³, 10⁻²}, inside the paper's stated ranges C ∈ (2⁻⁵, 2¹⁵) and γ ∈ (0, 0.01), tuned by 3-fold inner CV of the training rows in **every** condition |
| A | ComBat fitted on all 941 samples, then split (the paper's order) |
| B | ComBat fitted on the 70% training rows and applied to the held-out 30% |
| C_combat | ≡ B, and K_combat ≡ A: with a single leaking step the per-step conditions coincide with A and B by construction. Both labels are written to the metrics file so the per-step table is complete; no interaction term is defined. |

`C = 32, γ = 0.01` was selected in every one of the 40 runs, so the comparison is not confounded by
hyperparameter drift between conditions.

## Results

| condition | AUC (mean of 20 splits) | sd | min | max | accuracy | AUPRC |
|---|---|---|---|---|---|---|
| **A** — ComBat before the split (the paper) | **0.9698** | 0.0098 | 0.9472 | 0.9843 | 0.9260 | 0.9923 |
| **B** — ComBat inside the training set | **0.9747** | 0.0072 | 0.9567 | 0.9853 | 0.9246 | 0.9937 |
| C_combat (≡ B) | 0.9747 | | | | 0.9246 | 0.9937 |
| K_combat (≡ A) | 0.9698 | | | | 0.9260 | 0.9923 |

* **Published value 0.979 vs A0 0.9698** → |diff| = 0.9 pp ⇒ **reproduced** (plan §7, ≤ 5 pp). Condition A
  stands in for A0 because the authors' particular 70/30 split cannot be identified.
* **Δ = A − B = −0.49 pp**, 95% sample-level paired bootstrap **[−1.78, +0.19] pp** (1000 draws).
* |Δ| < 2 pp ⇒ **"no change"** at the plan's primary threshold and at both sensitivity thresholds (1 pp and
  5 pp). Conclusion: **Maintained**.

### Why the leak does not bite here

The sign is negative — the honest pipeline scores slightly *better* — and the interval covers zero, so the
honest reading is "no detectable effect" rather than "the leak helps". The mechanism is visible in the batch
sizes: the smallest batch holds 27 samples and the largest 312, so the per-batch location and scale that
ComBat estimates from 70% of a batch are nearly the same numbers it estimates from all of it. A whole-cohort
ComBat leaks information about each held-out sample only through its own contribution to its batch's mean and
variance, which is O(1/n_batch). This is the configuration in which an L2 batch-correction leak is expected to
be small, and it is: compare a design where a batch contributes a handful of samples, where the same step can
move a result by several points.

That makes N0209 a useful negative case for the manuscript: the leak is unambiguous, the paper's own numbers
reproduce, and the correction leaves the conclusion standing.

## Caveats

* 941 of 943 samples (above); 186 of 189 feature genes; 12,726 of 13,111 merged symbols.
* Fidelity **F3**: deposited series matrices instead of CEL/IDAT-level RMA and `neqc`, plus the assumptions
  above for settings the text does not state.
* The paper's classification-threshold search is not reproduced. AUC is threshold free, so the primary
  comparison is unaffected, but the audit's accuracy (0.926), sensitivity (0.989) and specificity (0.660) at
  a fixed 0.5 cut-off are **not** comparable to the paper's 0.929 / 0.934 / 0.906 — the cohort is 81% SLE and
  the paper tuned the cut-off for exactly that reason.
* The second L2 path (per-series quantile normalisation) is not tested.

## Paths

| what | where |
|---|---|
| prepare | `/home/ubuntu/rba-experiments4/studies/N0209/prepare.py` |
| run | `/home/ubuntu/rba-experiments4/studies/N0209/run.py` |
| gene sets (Table S1) | `/home/ubuntu/rba-experiments4/studies/N0209/table_s1_gene_sets.tsv` |
| metadata | `/home/ubuntu/rba-experiments4/studies/N0209/meta.yaml` |
| results | `/home/ubuntu/rba-experiments4/studies/N0209/results.json` |
| metrics | `/home/ubuntu/rba-experiments4/results/reproduction/N0209_metrics.tsv` |
| predictions | `/home/ubuntu/rba-experiments4/results/predictions/N0209.tsv.gz` |
| processed input | `/data/rba4/processed/N0209/{merged.pkl,samples.tsv,cohort_check.tsv}` |
| raw | `/data/rba4/raw/N0209/` |
