# N0084 — what the reproduction shows

## What was recovered from the released code
GEO carries the counts and the ages but not the discovery/validation assignment the clock depends on. The
Zenodo archive of the analysis code (10.5281/zenodo.10068529, `thereallda/enONE-paper`) carries
`Data/metadata.csv`, which holds all 122 libraries of the 61 aging-cohort subjects with the authors' own
**Discovery = 35 / Validation = 26** split, the processing batch (A to F), sex and age. That file is what makes
condition A0 possible at all, and `prepare.py` copies the split from it. (GEO's own `group:` characteristic is
a different division — 61 aging subjects against 8 CapZyme-validation subjects — and is not the clock split.)

The code also settles three things the text leaves open:
- `03_enONE.R` names the normalisation the paper reports as top-ranked: `top.norm # [1] "DESeq_RUVg_k4"`.
  That choice is held fixed in every condition here, which is conservative: the search that produced it also
  saw every sample, so holding it fixed understates the leak rather than inflating it.
- `05_NAD-RNA_dynamics.r` computes the age correlations with `sample.age <- metadata.uni$age`, i.e. **over all
  61 subjects**, discovery and validation together, and the leave-one-out loop then runs over the 35 discovery
  subjects. Each held-out subject's own age therefore helped choose its own features. This is the L1 path.
- `helper.R` confirms the metric: `MAE = median(abs(pred - obs))`, matching the paper's "median absolute error
  (MAE; unit, years)". It is a median, not a mean.

## Design
One row of the design matrix is one subject carrying that subject's Enrich and Input libraries, so a step
fitted on a set of subjects sees exactly those subjects' libraries. The outer scheme is the paper's:
leave-one-out over the 35 discovery subjects. The 26 validation subjects belong to the fit in every condition,
so **the only thing that changes between A and B is whether the held-out subject's own libraries and age were
used**. `genesets.R` runs edgeR on the fitting libraries for the three gene sets enONE derives
(`filterByExpr(min.count = 20)`, the 1000 least-enriched Drosophila anchor genes, the NAD-RNA list);
`pipeline.py` then does the DESeq (RLE) scaling and RUVg with k = 4 exactly as enONE's `normDESeq` and
`enRUVg` do, with an exact out-of-sample extension (the RLE reference and the right singular vectors of the
centred anchor block are stored, so a library outside the fit is normalised by its own median ratio to that
reference and placed in the stored factors by projection; `tests/test_N0084.py` asserts that the transform of
a subject does not depend on which other subjects are transformed with it).

## Result

| condition | normalisation fitted on | age correlation fitted on | median absolute error (years) | Pearson R |
|---|---|---|---|---|
| P (published) | — | — | **4.2** | **0.90** |
| A0 = A | all 61 | all 61 | **5.18** | 0.751 |
| B | the 60 others | the 60 others | **5.23** | 0.727 |
| C_norm = K_sel | the 60 others | all 61 | 5.01 | 0.771 |
| C_sel = K_norm | all 61 | the 60 others | 4.87 | 0.737 |

Median genes kept 27,331; NAD-RNAs 755 on all 61 subjects (745 to 793 in-fold); pre-selected features 1,675 on
all 61 against 1,680 in-fold.

**Reproduction.** A0 gives a median absolute error of **5.18 years against the published 4.2**, 23.4% above it
in relative terms, so by the plan's rule for error metrics (10% reproduced, 20% partial) this is
**not_reproduced**. Pearson R is 0.751 against the published 0.90. Two documented departures explain most of
the gap and neither could be closed without tuning towards the published value, which the brief forbids:
(i) the paper's combined clock has **31 features**, obtained by taking the union of the variables that two
single-omic elastic nets selected when fitted on a 70% partition of the discovery cohort — a further
all-discovery-label selection step that was not reproduced here; this audit hands the whole pre-selected set
(about 1,675 features) to one elastic net, which at the tuned setting keeps about 1,531 of them;
(ii) the NAD-RNA enrichment test is run here on the filtered raw counts with edgeR's own library-size offsets
rather than on the RUVg-corrected counts, to avoid a second R round trip per fold.

**A versus B.** The median absolute error rises by **0.048 years (95% paired bootstrap -1.50 to +1.41)** with
the plan's sign convention for errors (Delta = B - A). The "no change" band for an error metric is 2% of A,
i.e. 0.104 years, so this is **no change**, and the conclusion is *Maintained*: the leak is real and
documented in the authors' own code, and it is worth essentially nothing. The paired interval is about +/- 1.4
years wide because the estimate is a median over 35 subjects, so only a difference of well over a year would
have been detectable here; that is a limitation of the cohort size, not evidence of a small effect.

**What each step contributes.** Neither step contributes anything separable. Correcting only the normalisation
gives 5.01 years and correcting only the age correlation gives 4.87 years — both *better* than the published
order (5.18) and better than correcting both (5.23). The four values lie within 0.36 years of each other,
comfortably inside the paired interval, so the ordering among them carries no information. Pearson R moves the
same way and by as little (0.727 to 0.771 across all four).

## Limitations
- Fidelity **F3**: the authors' data and cohort split, their gene-set steps run through edgeR, their
  normalisation reimplemented from the enONE source, but with the two departures listed above and with
  `DESeq_RUVg_k4` held fixed instead of re-selected per fold.
- The hyperparameters (alpha and lambda over the authors' own grid, alpha in {0.01, 0.05, 0.1, 0.5, 1} and
  lambda = seq(0.1, 10, length.out = 10)) are chosen once per condition by leave-one-out over the discovery
  cohort, which is what `glmNetFit` does. That tuning reads the evaluation set and is itself a mild L6, but it
  is applied identically in every condition, so it cannot move A against B; it is recorded as a shared
  optimism rather than as the leak under test.
- The rRNA and TEC exclusion uses the annotation the authors name, Ensembl GRCh38.94.
- The validation cohort of 26 subjects is not scored here: the paper's own leave-one-out claim (MAE 4.2) is on
  the discovery cohort, and that is the claim under test.
