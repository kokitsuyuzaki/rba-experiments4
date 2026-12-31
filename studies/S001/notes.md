# S001 — the tensor's modes are the labels, so there is no out-of-sample projection

doi:10.3390/genes11121493, *Genes* 11(12):1493. Reason code **NO_OOS_EXTENSION**. No condition A or B was run,
and none can be: the judgement below is the deliverable.

## What the tensor is

For the real dataset the paper builds a fourth-order tensor (Section 2.6):

> "For real data, xijkm in R^(N x 24 x 2 x 3) represents the averaged value of the ith interval of the jth omics
> measurement group of the kth tissue (k=1: tumor, k=2: normal prostate) of the mth biological replicates
> (1<=m<=3)."

with N = 123,817 genomic intervals of 25,000 bp. There is no sample mode. A "sample" is a cell (j, k, m) of a
24 x 2 x 3 index grid, and the 144 samples are exactly the 144 cells. The prediction target is, in the paper's
own words (Section 4.2), "16 categorical classes composed of any pairs of eight mulitiomics measurement groups
and two tissues (tumor and normal prostate)". So one half of the label is the tensor's mode k and the other half
is a grouping of its mode j. The thing to be predicted *indexes the array*.

## What the validated pipeline does

Three fitted steps, all of them on all 144 samples (Sections 3.2 and 4.2):

1. HOSVD of the full 123,817 x 24 x 2 x 3 tensor; the component indices l1 = 1, l2 = 2, l3 = 1 are chosen by
   checking which singular value vectors line up with the known tissue and replicate structure — "u2k represents
   the distinction between a tumor (k=1) and normal prostate (k=2), while u1m represents the independence of
   biological replicates" — and l4 = 8 is then taken as the largest |G(1,2,1,l4)|. That is **L4**: the choice of
   component uses the labels of every sample.
2. 1447 of the 123,817 regions are selected from the chi-square(1) tail of the scaled entries of u(8,i). That is
   **L3**: the feature set comes from a decomposition that contains every sample.
3. The HOSVD is recomputed on the 1447 x 24 x 2 x 3 sub-tensor — again all 144 samples — and the discriminant
   feature of sample (j, k, m) is the product u(1,j) u(2,k) u(1,m). Leave-one-out applies to the linear
   discriminant analysis and to nothing else.

## Why no honest out-of-sample extension exists

The feature of a held-out sample needs u(l2=2,k\*) for its own tissue and u(l1=1,j\*) for its own measurement
group. Both are entries of a mode factor **indexed by the sample's class**, so choosing which entry to use *is*
knowing the class. There is no route round this:

* remove one cell (j\*, k\*, m\*) and the remaining array is no longer rectangular, so HOSVD is not defined on it;
* remove the whole mode-k slice and 72 samples — every tumour, or every normal — go with it, and u(.,k\*) ceases
  to exist;
* remove a mode-j slice (6 samples) or a mode-m slice (48 samples) and u(.,j\*) or u(.,m\*) likewise ceases to
  exist. Solving least squares for a new mode-j coordinate, the ordinary Tucker extension that `rba4.steps`
  provides, still leaves u(2,k\*) to be looked up by tissue.

The quantity that is unavailable at prediction time is therefore the held-out sample's own position along the
tissue mode, which is half of the answer. A substitute that supplied it — fixing k for the held-out sample,
classifying the measurement group only, or imputing the missing cell — would be a different method, so none was
built.

## The structure shows up in the paper's own numbers

Mode k has exactly two levels. The mode-k factor of an HOSVD is then a 2 x 2 orthogonal matrix, so its second
column — the paper's u2k — has one positive and one negative entry, necessarily. The values are non-negative
read averages, so the leading factors u(1,j) and u(1,m) of the other modes are of one sign. The product's
**sign is the tissue label by construction**. `structure_check.py` confirms this numerically on 20 random
non-negative tensors of the paper's exact shape: opposite signs in the tissue vector 20/20, single-signed group
and replicate vectors 20/20, and a feature whose sign separates the two tissues perfectly 20/20.

The published confusion matrices say the same thing, and they are the strongest evidence available because they
are the authors' own output:

| | Table 8, TD + LDA, leave-one-out | Table 7, random forest, out-of-bag |
|---|---|---|
| correct of 144 | 90 | 93 |
| error rate recomputed / in the caption | 0.375 / 37.5% | 0.354 / 35% |
| **tumour-vs-normal errors** | **0 of 144** | **37 of 144 (25.7%)** |
| measurement-group errors | 54 | 17 |

Table 8 is *exactly* invariant under swapping N for T in both the row and the column index: not one of its 256
cells changes, so whatever mistake it makes for `AR_N` it makes identically for `AR_T`, one column to the
right. It never puts a tumour on the normal side or the reverse. Table 7, the random forest on the same 144
samples and the same 16 classes, differs in 38 cells under the same swap and gets a quarter of that split
wrong. All 54 of the TD
pipeline's errors are in the measurement-group direction, where a single scalar feature has to separate eight
groups whose u(1,j) values are merely close together. Row sums of both tables match the per-assay group counts
of Table 2, and the recomputed error rates match the captions, so the transcription is sound.

## What this does and does not say

It says that the 62.5% accuracy of Table 8 is not an estimate of out-of-sample performance, because the half of
the task it never gets wrong is the half its input encodes. It does not say the 1447 selected regions are
uninteresting: the region selection is a description of the full dataset, and the enrichment results the paper
builds on it (DisGeNet prostatic neoplasms, PaGenBase LNCaP, TRRUST AR) are not touched by anything here. It is
also worth recording that on the real data the classification numbers do not favour the proposed method anyway —
0.375 error against the random forest's 0.354 — so the paper's superiority claim for the real dataset rests on
the number of regions selected and on their enrichment, not on this cross-validation.

## What was not done, and why

GSE130408 was not downloaded. The archive is 49 GB and the 144 bigWig files the paper uses are about 29 GB; with
no corrected analysis to compare against, that would produce a reproduction of condition A0 and nothing else.
No implementation is released (CODE_MISSING), so the exact ordering inside the Table 8 loop cannot be confirmed
beyond the sentences quoted above — but the ordering is not what makes the correction undefinable. The modes do.
