# N0089 — what the reproduction shows

## The paper states its own leak, and it is the whole effect
Two fitted choices sit outside the cross-validation loop. The low-expression gene filter is "computed exactly
once on the full 76-participant cohort before any cross-validation split exists" (Methods), an L2 path. The
training epoch is chosen by validation AUC on "that fold's own held-out validation partition; this same
partition was used both for epoch selection and for the fold's reported performance", an L6 path the authors
name and discuss under Limitations. Both quotations were verified against the full text. Evidence level **E1**.

## Sample dependence, recorded separately from the leak
32 of the 76 participants are 16 discordant monozygotic twin pairs. This is a dependence between samples, not
a preprocessing leak, and the plan requires it to be recorded on its own. **The folds respect it.** Every split
here is a `StratifiedGroupKFold(5)` on the pair identifier (`pair_<Pair grouping>` for a discordant twin,
`solo_<participant>` otherwise), which is what the paper says it does, and `run.py` asserts for each of the
100 folds that no pair straddles the boundary. The dependence therefore does not contribute to anything below,
and no condition here manipulates it.

## Result (20 repeated twin-aware 5-fold splits, the paper's own scheme)

| condition | filter fitted on | epoch chosen on | mean fold AUC | sd over the 20 repeats |
|---|---|---|---|---|
| P (published) | — | — | **0.624** | — |
| A0 = A | all 76 | the reported partition | **0.6108** | 0.064 |
| B | the fold's training rows | an inner validation split | **0.4591** | 0.075 |
| C_filter = K_epoch | the fold's training rows | the reported partition | 0.6108 | 0.064 |
| C_epoch = K_filter | all 76 | an inner validation split | 0.4601 | 0.076 |

**Reproduction.** A0 gives a mean AUC of **0.6108** against the published **0.624**, a difference of 1.3
percentage points, so the claim is *reproduced* by the plan's rule (<= 5 pp). The authors' split is itself a
random twin-aware group-stratified 5-fold repeated 20 times and is reproduced as such, so A0 and A are the
same run under two names.

**A versus B.** The mean fold AUC falls by **0.1516 (95% paired bootstrap over the 20 repeats: 0.1271 to
0.1801)**. The difference is positive in **all 20 repeats** (0.061 to 0.307). Honestly evaluated, the graph
attention network scores **0.459, below chance**. The conclusion is *Reversed*: the paper's claim is that the
GAT reaches a mean AUC of 0.624 and outperforms a graph convolutional network and five classical models, and
the model it describes has no discriminative ability at all once the epoch is chosen on data it is not
evaluated on. (The sample-level paired bootstrap on the pooled out-of-fold AUC, which the framework computes
by default, gives a smaller difference, 0.060 with interval -0.075 to 0.227, because pooling the five folds
discards exactly the per-fold advantage the epoch rule buys. The paper reports the mean of per-fold AUCs, so
that is the statistic quoted above.)

**What each step contributes.** The epoch rule contributes everything and the gene filter contributes nothing,
and the reason is measurable: the 300 variance-ranked gene nodes are **identical in 99 of the 100 folds**
whether the low-expression filter is computed on all 76 participants or on the fold's training rows alone
(median shared nodes 300 of 300; 17,188 genes survive the cohort-wide filter against a median of 17,195
in-fold). With the same nodes, the same fold graph and the same training seed, conditions A and C_filter are
bit-identical runs, which is why their AUCs agree exactly. The filter is a genuine L2 leak that happens to be
inert on this dataset.

The epoch numbers show why its effect is so large. The best epoch by test AUC has median **7.5** of 150; by
the inner validation AUC, median **10**. The mean test AUC at the *final* epoch is **0.438**. With 61 training
participants the network overfits within the first dozen epochs, so the maximum of a 150-point AUC curve read
off the evaluation partition is largely the maximum of noise — which is what the published 0.624 is.

## Other numbers
Fold-specific graphs hold a median of 3,962 unique edges (1,193 to 7,765) over 300 nodes, in the range the
paper reports ("approximately 2,900-5,500 unique edges across 300 gene nodes"). The cohort is 39 ADHD and 37
control over 44,546 gene symbols after summing isoforms and averaging technical replicates, matching the
paper.

## Limitations
- Fidelity **F2**: reimplemented from the text (the Figshare deposit was not used), with the architecture,
  optimiser, epoch count, node count, thresholds and repeat count as stated: GATConv 1 -> 64 with 2 heads then
  64 -> 32 with 1 head, ELU, dropout 0.4, global mean pooling, a 32 -> 16 -> 2 head, Adam at lr 1e-3 and
  weight decay 1e-4, 150 epochs, 300 variance-ranked nodes per fold, co-expression edges at |r| >= 0.6 from
  the fold's training rows and STRING v11.5 edges at confidence >= 0.4, both passed as edge attributes as the
  paper specifies.
- Where a gene pair carries both a co-expression and a STRING edge the larger weight is kept; the paper does
  not say, and this is recorded as an assumption.
- The inner validation partition used for the honest epoch is one twin-aware group-stratified fifth of each
  fold's training rows; the paper does not describe one, since it did not use one.
- Training ran on the GPU (torch 2.5.1+cu121 in a private directory, leaving the shared environment
  untouched). On the CPU one epoch of this graph costs about 13 core-seconds, so the 400 trainings needed for
  20 repeats were not feasible otherwise.
