# N0265 — CpG-Islands as Markers for Liquid Biopsies of Cancer Patients

*Cells* 9(8):1820 (2020), doi:10.3390/cells9081820, PMC7465093.

## Verdict in one line

A strong, explicitly stated L1 + L6 leak (E1, the authors say so themselves), but the conditions **cannot be
run**: 20 of the 35 HCC solid tumours have no processed methylation values in GEO at all, and the environment
has no 450k/EPIC IDAT pipeline. Recorded as **RAW_MISSING** (proximate cause **ENV_FAIL**), verdict
`not_assessable`.

## The cohort is not the problem — it is fully reconstructed

The triage note warned that "the per-series sample subsets are not specified". That turns out not to hold.
`prepare.py` names all 229 samples from fields deposited in GEO and reproduces **every** per-series count in
Table 1 exactly:

| series | arrays in GEO | selected | Table 1 | rule |
|---|---|---|---|---|
| GSE110185 | 6 | 2 | 2 | the two `cfDNA_NCF_pool_*` arrays (its only no-colorectal-finding pools) |
| GSE122126 | 90 (GPL21145) | 8 | 8 | `cfDNA_{old,young}_{male,female}_pool_rep{1,2}` |
| GSE130748 | 37 | 37 | 37 | all PBMC arrays |
| GSE77056 | 47 | 24 | 24 | `sample group: Healthy control` ("We used the non-addict samples") |
| GSE77269 | 60 | 20 | 20 | `tissue: Primary tumor` |
| GSE99036 | 32 | 15 | 15 | titles `Hepatocellular carcinoma YSHxxx` |
| GSE129374 | 44 | 22 | 22 | `disease state: Cirrhosis_with_HCC` |
| GSE40279 | 656 | 101 | 101 | age < 49 ("patients younger than 49") |

Totals: 229 = 57 cancerous (35 solid tumour + 22 cfDNA) + 172 healthy (10 cfDNA + 125 whole blood + 37 PBMC),
matching section 2.1's "10 + 22 + 35 + 125 + 37".

### Correction to Table 1 (and to the triage note)

Table 1 **interchanges the accessions of its two healthy-cfDNA rows**. It lists GSE110185 with the identifier
`cf_Moss_x` and n = 8, and GSE122126 with `cfDNA_NCF_pool_x` and n = 2. In fact `cfDNA_NCF_pool_A/B` is
GSE110185's own naming for its two no-colorectal-finding pools (GSE110185 holds six arrays in total and only
those two are NCF pools), while "Moss" is Moss et al., i.e. GSE122126, whose healthy cfDNA is exactly eight
pooled arrays (old/young × male/female × two replicates). Read that way round, the counts come out right;
read as printed, GSE110185 would have to supply eight arrays it does not contain — which is exactly the
"8 listed but 6 deposited" discrepancy that triage flagged. Recorded in `meta.yaml` and in `results.json`.

## Leak classification: L1 + L6 at E1, and L2 *not* established

The triage row classified this as an L2 case ("normalisation of all samples together"). The audit's reading
is different, and both parts are recorded.

**L1, evidence level E1 — the authors state it.** Table 2 caption:

> The features were selected from the complete dataset.

Section 3.2:

> Given a set composed of all the datasets shown above, a random forest trained with features selected by all
> three feature selections was able to identify cfDNA samples as healthy or cancerous. The dataset was split
> randomly to a training set of 60% of the sample size and a test set of 40%. Using ANOVA in combination with
> random forest yielded an average accuracy score of 0.98 ± 0.009 in a 10-fold cross validation

So the ANOVA F-value, mutual-information and LASSO selections of 1–10 CpG islands see all 229 samples **and
their labels** before the split and before the cross-validation whose accuracy is reported. With only 1–10
features chosen from hundreds of thousands of islands, this is about as strong an L1 path as the corpus
contains.

**L6, evidence level E1 — again in the authors' own words:**

> The AUROC and average precision score are nearly 1 in all three combinations, which is due to using AUROC as
> a scoring function for the hyperparameter tuning.

A 500-iteration random search scored by AUROC on the same evaluation whose AUROC is then reported.

**L2 — not established.** The quoted sentence is section 2.2:

> The normalisation was done with all samples in one set after combining them and discarding sites that do not
> occur in all samples.

The normalisation named in that section is BMIQ. BMIQ (Teschendorff et al. 2013) rescales each array's type II
probes onto a beta mixture fitted to that *same array's* type I probes, and RnBeads applies it array by array;
no parameter is estimated across samples. On this audit's reading, therefore, the sentence describes the
combined RnBeads set object and a label-free intersection of shared sites, not a cross-sample estimator. The
quote is kept in `meta.yaml` with this reading stated explicitly, and L2 is recorded as **LEAK_UNCERTAIN**
rather than asserted. It makes no practical difference here: the L1 path is overwhelming and nothing can be
run either way.

## Why nothing could be run

1. **GSE77269 deposits no processed values.** Its series matrix declares `!Sample_data_row_count = 0` for all
   60 arrays (confirmed in `/data/rba4/processed/N0265/availability.tsv`); the only supplementary file GEO
   offers is `GSE77269_RAW.tar`, 932 136 960 bytes of Illumina 450k IDATs. Those 20 arrays are 20 of the 35
   HCC solid tumours — more than half of one of the two cancerous groups.
2. **No IDAT pipeline is available.** Converting IDATs to beta values needs minfi, illuminaio, sesame, RnBeads,
   wateRmelon or methylprep. None is installed in `/data/conda/envs/rba4-r` or `/data/conda/envs/rba4-py`, and
   none of the installed R packages reads the format.
3. **Even the other 209 samples are not the paper's matrix.** Their deposited beta values come from eight
   different submitter pipelines, whereas the paper imported every series into RnBeads and normalised them
   together. Rebuilding the matrix that *enters* the feature selection would mean re-running the authors'
   pipeline from IDATs for every series, not only for GSE77269.
4. **Dropping the 20 arrays is not an option.** It would leave 15 of 35 solid tumours and change the
   composition of a class, i.e. evaluate a different cohort; section 3 of the analysis plan excludes that, and
   the published 0.98 would no longer be the comparison value.

Nothing was tuned towards the published 0.98 and no condition was fabricated. What *is* established and
recorded is the leak itself, at the highest evidence level, on the authors' own sentences.

Also noted: section 2.4 says "The scripts are available in a Github repository linked in the Supplementary
Materials", but the article carries no supplementary-materials section and no repository URL — CODE_MISSING.

## What would unblock it

Install `methylprep` (python) or `minfi` + `illuminaio` (R), fetch `GSE77269_RAW.tar` and the IDATs of the
other seven series, and rebuild the island matrix in RnBeads order. That is a package-installation and
~10 GB-download job, not a method question, so it is worth re-commissioning if the environment changes.

## Paths

| what | where |
|---|---|
| cohort reconstruction | `/home/ubuntu/rba-experiments4/studies/N0265/prepare.py` |
| reason-code recorder | `/home/ubuntu/rba-experiments4/studies/N0265/run.py` |
| metadata | `/home/ubuntu/rba-experiments4/studies/N0265/meta.yaml` |
| results | `/home/ubuntu/rba-experiments4/studies/N0265/results.json` |
| metrics stub | `/home/ubuntu/rba-experiments4/results/reproduction/N0265_metrics.tsv` |
| sample list | `/data/rba4/processed/N0265/cohort.tsv` |
| availability table | `/data/rba4/processed/N0265/availability.tsv` |
| raw | `/data/rba4/raw/N0265/` |
