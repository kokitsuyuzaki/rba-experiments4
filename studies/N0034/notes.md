# N0034 — what the reproduction shows

## Which 14 samples the reported 100% belongs to

The paper's headline training-set figure is a leave-one-out accuracy on "the training set (R5; n = 14)", and
R5 is defined only as a branch of an unsupervised condition tree, with no list of members. The 14 samples are
nevertheless fixed by the deposited data rather than guessed. The secondary validation "generated technical
replicates by running the cRNA samples of septic patients in region R5 (n = 14) of our training set on the new
BeadChip platform", and the GPL6947 series matrix contains exactly 14 arrays whose titles begin with `Rerun_`:
I001, I008, I009, I010, I012, I014, M001, M002, M006, M007, M008, M009, M012, M014 — eight melioidosis and six
other-organism patients, as Figure 8a states. Their GEO `Pathogen:` characteristics are 8 *B. pseudomallei*,
1 *C. albicans*, 2 *E. coli*, 1 *Salmonella* spp., 1 *S. aureus* and 1 *Streptococcus* non A,B, which is
exactly the composition the Results give for R5. The agreement is on all six organisms including the two that
appear in more than one region, so the identification is determined, not assumed.

A second check of the input: the GPL6106 series matrix is the per-sample BeadStudio `AVG_Signal` of the raw
files multiplied by one constant per array (factors 0.7233 to 1.4127, within-array standard deviation of the
ratio at most 2.7e-7). That is the across-array average normalisation the Methods describe, so the series
matrix is the paper's step-1 data and is used as the signal matrix; the detection P-values, which the series
matrix does not carry, come from the 67 raw per-sample files.

## Reproduction of the published number

Not reproduced exactly. Applying the paper's documented selection rule — detection P < 0.01 in at least two
samples, then Welch t-test P < 0.01 with at least a 1.5-fold difference of the group means — to all 14 samples
keeps **202 probes**, and five-nearest-neighbour leave-one-out classification on them gets **13 of 14 correct
(92.9%)**, with all six other-organism patients and seven of eight melioidosis patients right. Against the
published 100% that is a 7.1 pp gap: **partial** by the plan's rule. Condition A0, which takes the per-gene
medians and the detection calls from all 67 arrays of the platform instead of the 14, gives the same 13 of 14.

Two things stand between this and the published figure, and neither can be closed from the paper. First, the
paper's starting point of "significantly different transcripts ... changing by at least 1.5-fold" is not the
classifier: GeneSpring GX 7.3's k-nearest-neighbour class prediction then ranked that set down to 37
classifiers (40 Hu6 V2 probes), and how it did so is not described. Second, the `P-value ratio cutoff = 0.9`
that the paper reports is GeneSpring's threshold for declining to call a sample; scikit-learn's k-nearest
neighbours always calls one, so a sample GeneSpring might have left unclassified is scored as an error here.

A direct test of the first point: condition A0_table5 replaces the refitted selection with the paper's own
published signature — the 49 Hu6 V2 probes whose BeadStudio symbol matches one of the 37 genes of Table 5 (36
of the 37 are on the chip once the 2008 aliases are used: FAM26F as C6orf32, MYOF as FER1L3, AGPAT9 as
HMFN0839, C16orf75 as MGC24665, ROBLD3 as MAPBPIP; SEPT4 carries no symbol in this annotation). That gives
**12 of 14 (85.7%)**, worse than the refitted selection. So the published list does not by itself deliver 100%
under this classifier either, and the 7.1 pp gap is not a selection-rule disagreement that a better guess at
GeneSpring's ranking would fix.

The selection itself does agree substantially with the paper: of the 36 Table 5 symbols present on the chip,
**28 are among the 187 symbols of the 202 probes** the documented rule keeps (AIF1, APOL3, ASPHD2, C19orf12,
CD74, DUSP3, ELMO2, FER1L3, HLA-DMA, HLA-DMB, HLA-DRA, HMFN0839, LAP3, MAPBPIP, MSRB2, MTHFD2, PSMA5, PSMB2,
PSMB8, PSME2, RARRES3, SSB, STX11, TMSB10, UBE2L3, WARS, ZAK, ZNF281). The eight not recovered are C6orf32,
CFH, HLA-DPA1, HLA-DRB3, IQWD1, LGALS3BP, MGC24665 and OLR1.

## Moving the fitted steps inside the loop

With 14 samples one patient is 7.1 pp, and that is the size of everything measured here.

| condition | correct of 14 | accuracy | AUROC |
|---|---|---|---|
| A0 (paper's order, references from all 67 arrays) | 13 | 0.929 | 0.979 |
| A (paper's order, everything fitted on the 14) | 13 | 0.929 | 0.979 |
| A0_table5 (the published 37-classifier list) | 12 | 0.857 | 0.938 |
| B (all three steps inside the fold) | 12 | 0.857 | 0.948 |
| C_pergene (only the per-gene median corrected) | 13 | 0.929 | 0.979 |
| C_detect (only the detection filter corrected) | 13 | 0.929 | 0.979 |
| C_select (only the t-test selection corrected) | 11 | 0.786 | 0.927 |
| K_pergene (only the per-gene median still global) | 11 | 0.786 | 0.927 |
| K_detect (only the detection filter still global) | 12 | 0.857 | 0.948 |
| K_select (only the selection still global) | 13 | 0.929 | 0.979 |

**A − B = +7.1 pp accuracy (one patient), 95% paired bootstrap [0.0, +21.4] pp**; AUROC +3.1 pp [0.0, +12.1].
The whole of it is the supervised selection: A − C_select = +14.3 pp [0.0, +35.7], while A − C_pergene and
A − C_detect are exactly 0.0 pp [0.0, 0.0]. The interaction term, (A−B) − sum of the (A−C_i), is −7.1 pp — that
is, correcting the selection alone costs more than correcting everything, because K_select (selection global,
normalisation in the fold) recovers A exactly while C_select (selection in the fold, normalisation global)
loses two patients. At n = 14 this ordering is one or two samples wide and should not be read as structure.

### The same conditions with the paper's own probe count

Because GeneSpring's ranking step is undescribed, a second model keeps only the 40 most significant probes — the
number the paper reports for its 37 classifiers — in place of the full P < 0.01 / 1.5-fold set. Under that model
**every condition gives 13 of 14 (92.9%)**: A − B = 0.0 pp accuracy [0.0, 0.0], and A − C is exactly zero for all
three steps. Only AUROC separates them, A 1.000 against B 0.9688, a difference of +3.1 pp [0.0, +13.3], with A0
at 0.9896 and A0_table5 at 0.9375.

Two things follow. First, the one-patient A − B difference of the main model is not robust to the one choice the
paper leaves open: cut the selection to the paper's own probe count and it disappears. Second, condition A's
AUROC of exactly 1.000 shows the misclassified patient is a vote-threshold artefact, not a separation failure —
the risk ordering of all fourteen is perfect, and five-nearest-neighbour voting puts one melioidosis patient on
the wrong side of it. GeneSpring's "P-value ratio cutoff = 0.9", which lets its classifier abstain, is exactly
the kind of device that would turn that into an unclassified sample rather than an error, and plausibly accounts
for the remaining gap to 100%.

Why the per-gene normalisation contributes nothing is worth stating, because it is a property of the step and
not of this dataset: dividing every probe by a constant leaves each probe's Welch t statistic, fold change and
rank unchanged, so the only thing the per-gene median can touch is the Euclidean distance the classifier uses.
The same argument covers the BeadStudio across-array average normalisation, which is one multiplicative
constant per array.

The number of probes the selection keeps does move: 202 when fitted on all 14, median 175.5 and range 160 to
294 across the folds of condition B.

## What this does to the paper's claim

The claim audited is an accuracy level — a 37-transcript signature separating septicemic melioidosis from other
sepsis "with 100% accuracy in a training set". Condition A0 does not reproduce it (92.9%, a 7.1 pp gap), so by
section 9 of the plan the verdict on the conclusion is **Inconclusive**: the A − B interval is 21.4 pp wide and
includes zero, A0 is only partial against P, and the difference falls to exactly zero under the second model. What can be said positively is that the direction and the size
of the leak's effect are one patient out of fourteen, and that the paper's own independent validation — 78% in
region R9 and 80% in the second test set, with the signature fixed — is untouched by the L1 path and remains
the better evidence for the signature. The reported 100% is a resubstitution-flavoured figure in the weak sense
that the features were chosen from the same fourteen labels that the leave-one-out loop then scored.
