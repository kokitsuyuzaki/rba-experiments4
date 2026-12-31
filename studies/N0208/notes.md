# N0208 — A multi-algorithm machine learning framework identifies FGD5, LRRC36, C8B and MYOC as novel diagnostic biomarkers in lung adenocarcinoma

*Discover Oncology* (2026), doi:10.1007/s12672-026-04505-3, PMC12923698. No code is released: the article
lists the R packages it used but gives no repository, script or data-availability link, and does not say which
113 of the possible combinations of its 12 base algorithms were run (CODE_MISSING, METHOD_UNDERSPECIFIED).

## Verdict in one line

Two leaking paths, both at E1 from the authors' own sentences. The published "mean AUC of 100%" reproduces
(A0 = 0.9864 for the pair the paper names), and over a pooled 10-fold design the two paths together move the
AUC by **+0.63 pp (95% paired bootstrap −0.93 to +2.63 pp)** — with the per-step conditions attributing
**+1.24 pp to the choice of model on the reported evaluation and −0.24 pp to the harmonisation**. Conclusion:
**Maintained**. The headline "100%" turns out to rest on an aggregation choice rather than on either leak.

## The two paths, separated

**L2 — ComBat across the training series and all seven validation series.** Materials and methods:

> To address potential batch effects arising from different experimental batches, we applied the ComBat
> algorithm from the sva R package to harmonize the combined dataset prior to model training

**L6 — the model chosen by the AUC of the reported evaluation.** Materials and methods:

> Based on the DEGs identified from the training set (GSE32863), this study applied a combination of 113
> machine learning algorithms to conduct an in-depth analysis across all datasets for screening the most
> critical core genes.

> The performance was assessed by calculating the Area Under the Receiver Operating Characteristic Curve (AUC)
> for each algorithm across all datasets, visualized via heatmaps, to identify the best-performing algorithm
> combination.

and Results:

> The RF + NaiveBayes model demonstrated superior performance, achieving a mean AUC of 100% [15] (Fig. 7a).
> This approach identified four core genes: FGD5, LRRC36, C8B, and MYOC.

So the winner among 113 candidates is chosen on the same AUC that is then reported, and that AUC is computed
over the validation series that ComBat has already seen. The brief asked for these two to be separated by the
per-step conditions, and they are.

**What is not a leak here.** The differential-expression step is restricted to the training series by the
paper's own words ("Based on the DEGs identified from the training set (GSE32863)"), so it is fitted on the
fold's GSE32863 training rows in *every* condition of this audit. Holding it fixed is what makes C_combat and
C_tuning isolate exactly the harmonisation and the model choice. The per-array log2 transform is a within-sample
operation.

## The cohort

`prepare.py` merges the eight series by gene symbol (probes collapsed to symbols by averaging log2 values;
series whose maximum exceeds 100 are log2-transformed first), giving **866 samples × 11,302 shared symbols**
(680 LUAD, 186 normal). Every per-series count in Table 1 is reproduced exactly bar one:

| series | platform | Table 1 normal/LUAD | reconstructed |
|---|---|---|---|
| GSE118370 | GPL570 | 6 / 6 | 6 / 6 |
| GSE136043 | GPL13497 | 5 / 5 | 5 / 5 |
| GSE140797 | GPL13497 | 7 / 7 | 7 / 7 |
| GSE10072 | GPL96 | 49 / 58 | 49 / 58 |
| GSE32863 (training) | GPL6884 | 58 / 58 | 58 / 58 |
| GSE31210 | GPL570 | 20 / 226 | 20 / 226 |
| GSE30219 | GPL570 | 14 / 293 | 14 / 293 |
| GSE7670 | GPL96 | 26 / 26 | **27 / 27** |

GSE7670 deposits exactly 27 tumour/adjacent-normal adenocarcinoma pairs and Table 1 says 26 without saying
which pair was dropped, so all 27 are kept: 866 against the paper's 864. Table 1's own total (185 + 679 = 864)
reconciles with the abstract's "1398 samples, comprising 238 normal lung tissues and 1160 lung adenocarcinoma
tissues" once TCGA's 53 + 481 are added, so the reconstruction is of the right cohort.

### A caveat about the cohort that is the paper's, not the audit's

GSE30219's "293 LUAD" in Table 1 is **every tumour histology deposited in that series**, not its
adenocarcinomas: 85 ADC, 61 SQC, 56 LCNE, 39 BAS, 24 CARCI, 21 SCC, 4 other, 3 LCC (against 14 "Non Tumoral
Lung"). Only 85 of those 293 are adenocarcinoma. This audit reproduces the paper's grouping faithfully — the
object of measurement is that paper's pipeline — but it should be said plainly that the diagnostic claim rests
on a cohort in which 208 of its 680 "LUAD" samples are other lung cancers. That is independent of, and larger
than, either leak.

## Design of the conditions

The authors' split **cannot carry condition B.** ComBat has no out-of-sample extension for a batch that was
absent when it was fitted: holding out a whole series leaves that series' location and scale parameters
undefined, and `rba4.steps.ComBat.transform` asserts as much. So:

* **A0** reruns the authors' design exactly — fit everything on GSE32863, apply to the seven validation
  series, take the AUC of each of the eight datasets and average — for all twelve pairs, with ComBat fitted on
  all eight series as the paper describes. This is where the published value is checked.
* **A, B, C, K** run on a **pooled stratified 10-fold cross-validation** of the merged 866-sample cohort, in
  which every series appears on both sides of every fold so that ComBat always has parameters for every batch.
  This is where the Delta is measured.

| | |
|---|---|
| candidate set | selector ∈ {RF importance, LASSO (L1 logistic, C = 0.1), Ridge (L2 logistic)} × classifier ∈ {RF, Gaussian Naive Bayes, radial SVM, LDA} = **12 pairs**, all six algorithms among the paper's own twelve base algorithms |
| core genes | k = 4, fixed from the paper's reported result, not tuned |
| DEGs | limma moderated t on the fold's GSE32863 training rows, BH q < 0.05 and \|log2FC\| ≥ 1 — exactly the paper's stated criteria; 898 genes pass on the full training series |
| A | ComBat on all samples **and** the pair chosen by the pooled out-of-fold AUC (the paper's order) |
| B | ComBat refitted inside each training fold **and** the pair chosen by a 3-fold inner cross-validation of that fold's training rows |
| C_combat | only the harmonisation moved inside the fold (= K_tuning) |
| C_tuning | only the model choice nested (= K_combat) |
| repetitions | 5 (plan §6: one repetition of B exceeds ten minutes) |

Because the 113-combination list is not published, the L6 condition measures selection among **12** candidates,
not 113. The reconstruction contains the paper's winning pair, and more candidates can only increase the
selection effect, so the figure below is a **lower bound** on the paper's own.

## Results

### A0 — the published value

| pair | mean AUC over the 8 datasets | pooled AUC over the 866 samples | core genes |
|---|---|---|---|
| **RF + Naive Bayes** (the paper's model) | **0.9864** | 0.9025 | CDO1, CLEC1A, FMO2, JAM2 |
| LASSO + LDA (best of the twelve) | **0.9972** | 0.9430 | AGER, FABP4, GCNT3, SFTPC |
| LASSO + Naive Bayes | 0.9946 | 0.9376 | " |
| RF + LDA | 0.9882 | 0.9184 | CDO1, CLEC1A, FMO2, JAM2 |
| LASSO + RF | 0.9788 | 0.9271 | AGER, FABP4, GCNT3, SFTPC |
| RF + RF | 0.9647 | 0.8798 | CDO1, CLEC1A, FMO2, JAM2 |
| the remaining six | 0.816 – 0.934 | 0.761 – 0.908 | |

Published 1.00 against A0 = **0.9864** for the pair the paper names ⇒ |diff| = 1.4 pp ⇒ **reproduced**
(plan §7, ≤ 5 pp). By the paper's own selection rule the winner of these twelve is LASSO + LDA at 0.9972,
0.3 pp from the published value, so the claim reproduces on either reading.

**Where the "100%" comes from.** The reported statistic is the *mean of the per-dataset AUCs*, and four of the
eight datasets are either the training series itself (GSE32863) or series of 10–14 arrays (GSE118370,
GSE136043, GSE140797). All four reach exactly 1.000 for essentially every pair. Pool the same 866 samples into
one ROC instead of averaging by dataset and the best model scores **0.9430** — 5.4 pp below the headline.
That gap is produced by the aggregation, before any question of leakage, and it is larger than either leak
measured below.

My reconstruction's core genes are not the paper's FGD5, LRRC36, C8B and MYOC. That is expected and is not a
reproduction failure: the candidate set is a documented 12-pair subset of an unpublished 113, and the selector
hyperparameters are not stated. For the record, of the paper's four genes LRRC36 (q = 5.7 × 10⁻¹⁹,
|log2FC| = 1.82) and C8B (q = 2.1 × 10⁻¹⁶, 1.37) are in the 898-gene DEG set, MYOC misses the fold-change
threshold (q = 1.8 × 10⁻¹³, |log2FC| = 0.97) and FGD5 has no probe on the intersection of the four platforms.

### A, B and the per-step conditions — pooled 10-fold, 5 seeds

| condition | what is fitted on everything | AUC | accuracy | AUPRC |
|---|---|---|---|---|
| **A** | ComBat **and** the model choice (the paper's order) | **0.9679** | 0.9307 | 0.9901 |
| **B** | neither | **0.9616** | 0.9300 | 0.9871 |
| C_combat ≡ K_tuning | the model choice only | 0.9703 | 0.9344 | 0.9904 |
| C_tuning ≡ K_combat | ComBat only | 0.9555 | 0.9275 | 0.9854 |

| quantity | AUC, percentage points | 95% paired bootstrap |
|---|---|---|
| **Δ = A − B** (both paths) | **+0.63** | **[−0.93, +2.63]** |
| A − C_combat (the **harmonisation** path) | **−0.24** | [−1.82, +1.13] |
| A − C_tuning (the **model-choice** path) | **+1.24** | [−0.76, +3.23] |
| Σ of the per-step contributions | +1.00 | |
| interaction (A−B) − Σ(A−C_i) | −0.37 | |

* |Δ| = 0.63 pp < 2 pp ⇒ **"no change"** at the plan's primary threshold, and also at the 1 pp sensitivity
  threshold. Conclusion: **Maintained**.
* The attribution the brief asked for is unambiguous in sign even though every interval covers zero: **the
  choice of model on the reported evaluation carries essentially all of the inflation (+1.24 pp) and the
  ComBat harmonisation carries none (−0.24 pp)**. The two paths overlap slightly rather than adding
  (interaction −0.37 pp), which is what one expects when both act through the same selection step.
* A second signature of the L6 path, independent of the metric: in condition A only **two** of the twelve
  pairs are ever chosen (LASSO+RF in 3 of 5 seeds, RF+RF in 2), while in condition B, where the choice is made
  inside each training fold, **six** different pairs win across the 50 folds (LASSO+RF 25, RF+RF 14,
  LASSO+SVM 7, RF+SVM 2, LASSO+NB 1, RF+NB 1). A single global winner is exactly what selecting on the
  reported evaluation manufactures.

### Why the harmonisation path is inert

Same mechanism as in N0209: the batches are large (58–307 arrays), so ComBat's per-batch location and scale
estimated from 90% of a batch are nearly the ones estimated from all of it, and a held-out sample leaks only
through its O(1/n_batch) contribution to them. ComBat-across-the-split is the headline charge against this
paper in the triage note, and it turns out to be the smaller of its two problems — which is itself the kind of
result this audit exists to produce.

## What could not be done

* **Condition B on the authors' own split** — impossible for ComBat, as above. Reported as A0 instead.
* **The real 113-combination candidate set** — not published (METHOD_UNDERSPECIFIED). The L6 figure is a
  lower bound over 12 candidates.
* **The ensembles.** The paper says its 113 combinations "included 12 base algorithms and their various
  ensembles" and that predictions were weighted and averaged; the weighting is not described, so only the
  selector+classifier pairing is reconstructed.
* **The number of core genes** is fixed at the paper's four rather than searched, so no leak is attributed to
  choosing it.
* 5 repetitions rather than 20, recorded in `docs/amendments.md`.

## Paths

| what | where |
|---|---|
| prepare | `/home/ubuntu/rba-experiments4/studies/N0208/prepare.py` |
| custom steps | `/home/ubuntu/rba-experiments4/studies/N0208/pipeline.py` |
| run | `/home/ubuntu/rba-experiments4/studies/N0208/run.py` |
| tests | `/home/ubuntu/rba-experiments4/tests/test_N0208.py` |
| metadata | `/home/ubuntu/rba-experiments4/studies/N0208/meta.yaml` |
| results | `/home/ubuntu/rba-experiments4/studies/N0208/results.json` |
| metrics | `/home/ubuntu/rba-experiments4/results/reproduction/N0208_metrics.tsv` |
| predictions | `/home/ubuntu/rba-experiments4/results/predictions/N0208.tsv.gz` |
| processed input | `/data/rba4/processed/N0208/{merged.pkl,samples.tsv}` |
| raw | `/data/rba4/raw/N0208/` |
