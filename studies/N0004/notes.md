# N0004 — what the reproduction shows

## The dataset
GSE10072 parses to 107 samples, 58 "Adenocarcinoma of the Lung" and 49 "Normal Lung Tissue", which is the
58 / 49 split the paper's Table 1 gives. The paper says the matrix holds 12,937 genes; collapsing GPL96 to gene
symbols with the current annotation gives 13,101 if multi-gene probes contribute their first symbol and 12,502 if
they are dropped, so the published count is bracketed but not matched. 21,156 of the 22,283 probe sets carry a
symbol. Nothing was tuned to close that gap.

## The released code decides three things the text leaves open
The MSPJ repository (`libcell/MSPJ`, branch `master`) was downloaded and read. Three findings change what the
audit can claim, and all three are recorded in `meta.yaml` under `leakage.code_findings`:

1. **The third of MSPJ's three gene lists removes nothing.** `Chunk05` sets `deg.svm <- top.features$FeatureName`,
   the *complete* ranked feature list of the multiple SVM-RFE, so `deg.int <- intersect(intersect(deg.meta,
   deg.svm), deg.per)` reduces to the meta-analysis list intersected with the permutation-test list. On all 107
   samples the meta-analysis list has 5,688 genes, the permutation list 7,560, and the intersection is 5,688 —
   the meta-analysis list is wholly contained in the permutation list, so the permutation test removes nothing
   either. Running the SVM-RFE ranking separately confirms that all ten chosen genes sit inside its top 30 %, the
   cut-off the paper applies to rank-based lists, so the restriction would have been empty even if it had been
   applied.
2. **The "top ten biomarkers" are not the ten smallest p-values in the released code.** `Chunk07` takes
   `deg.int[1:10]`, and R's `intersect` preserves the order of its first argument, which is matrix row order.
   With the matrix sorted by gene symbol the released indexing returns `AACS, AAMP, AARS, AASDHPPT, AATF,
   ABCA12, ABCA4, ABCB4, ABCB6, ABCB8` — an artefact, not a signature. The paper's text says "The top 10 DEGs
   from five DEG identification methods were ranked by the p-value", so the audited conditions use the p-value
   ranking, which gives `FAM107A, EDNRB, CA4, CD36, NPR1, CDH5, HIGD1B, JAM2, VWF, TCF21` — all plausible lung
   endothelial and alveolar markers.
3. **The evaluation is ten outer folds with pooled probabilities, not the nested 5-fold the text describes.**
   `Chunk07` sets `folds <- 10` and concatenates each fold's held-out probabilities into one ROC; the `cross = 5`
   argument of `e1071::svm` is an internal accuracy estimate and tunes nothing. The code's scheme is used.

## What the leak is
`Chunk07` computes `deg.int` on the whole `input` — every sample and every label — builds `sam.iris <- input[,
c("sam.lab", deg.int[1:10])]` from it, and only then draws the ten folds. The ten genes the classifier is given
were chosen with the held-out samples' labels in hand. The same is true of every comparison method in `Chunk08`.

## What the correction costs
Twenty repetitions of the released ten-fold scheme, with each method selecting its own ten genes:

| method | AUROC A | AUROC B | accuracy A | accuracy B |
|---|---|---|---|---|
| MSPJ | 1.0000 | 0.9980 | 1.0000 | 0.9743 |
| limma | 0.9996 | 0.9979 | 0.9897 | 0.9748 |
| t-test | 0.9996 | 0.9989 | 0.9818 | 0.9752 |
| Wilcoxon | 1.0000 | 0.9993 | 1.0000 | 0.9850 |
| SNR | 1.0000 | 0.9973 | 1.0000 | 0.9715 |
| RF | 0.9990 | 0.9983 | 0.9846 | 0.9827 |

Only one step is fitted, so the per-step conditions coincide with A and B (`analysis_plan` section 10) and
`run_conditions` emits no C or K rows.

Sample-level paired bootstrap, 1000 draws:

| method | AUROC A − B | 95 % interval | accuracy A − B | 95 % interval |
|---|---|---|---|---|
| MSPJ | +0.20 pp | 0.00 to +0.91 | +2.57 pp | 0.00 to +6.54 |
| limma | +0.18 pp | 0.00 to +0.90 | +1.50 pp | 0.00 to +4.67 |
| t-test | +0.06 pp | −0.04 to +0.42 | +0.65 pp | −1.87 to +2.80 |
| Wilcoxon | +0.07 pp | 0.00 to +0.35 | +1.50 pp | 0.00 to +4.67 |
| SNR | +0.27 pp | 0.00 to +1.12 | +2.85 pp | 0.00 to +6.54 |
| RF | +0.07 pp | −0.25 to +0.91 | +0.19 pp | −2.80 to +3.74 |

The leak is real and its signature is unmistakable — MSPJ, Wilcoxon and SNR classify **all 107 samples correctly
in every one of the twenty repetitions** when their ten genes are chosen on the full dataset, and none of them
does so when the choice is made inside the fold — but the size of the effect is small, because lung
adenocarcinoma against normal lung in GSE10072 is close to linearly separable on almost any ten reasonable genes.
By the thresholds of `analysis_plan` section 8 the AUROC difference is a non-effect for every method, and the
accuracy difference is a non-effect for four of the six.

The selections themselves tell the same story more sharply. Under condition A each method reproduces its
all-sample ten-gene set exactly (Jaccard 1.0); under condition B the per-fold sets overlap that reference at a
Jaccard of 0.69 for MSPJ, 0.65 for limma, 0.57 for the t-test, 0.73 for Wilcoxon and 0.70 for SNR. About a third
of the published signature is an artefact of having looked at all the samples. (The random-forest importance
selector is unstable in both conditions, Jaccard 0.06 under A, because its ranking changes with the forest's seed
even when the sample set is fixed; its two conditions are therefore not comparable in the way the others are and
its row should be read with that in mind.)

## Reading
The claim under test is a ranking claim: "among these methods MSPJ had the best performance in most small gene
expression datasets, especially those with sample size below 30". No numeric performance figure for GSE10072 is
printed anywhere in the open-access record — the AUC, accuracy, sensitivity and specificity of the eleven methods
appear only as figure panels — so there is no published value to reproduce, and the verdict on the reproduction is
`no_published_value`.

On the ranking the audit is genuinely inconclusive, and for a reason worth stating plainly. Under condition A
MSPJ ties for first place at AUROC 1.0000, with Wilcoxon and SNR; under condition B it falls to fourth of six, at
0.9980 against Wilcoxon's 0.9993. The rank order does change. But all six methods lie between 0.9973 and 0.9993
under condition B, a spread of 0.2 pp, far inside each method's own bootstrap interval, so no ordering among them
can be asserted from this dataset. GSE10072 has 107 samples and is not the "sample size below 30" regime in which
the paper locates its advantage; the audit measures the leak's effect on this dataset faithfully and cannot
settle the comparison the paper is actually making.
