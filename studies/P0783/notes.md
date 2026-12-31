# P0783 — what the reproduction shows

## The paper's order, and why it is a leak

Two sentences of Methods / Model evaluation define the pipeline whose number the abstract reports:

> "Relief was first applied to the entire dataset to rank features by importance. An algorithm was subsequently
> trained and tested via stratified 10-fold cross-validation using scikit-learn default hyperparameters and the
> top-ranked feature, the top 1 + 2 features, the top 1 + 2 + 3 features, and so on. Consequently, the number of
> feature subsets tested equals the total number of features within the feature pool. The feature subset with
> the highest average AUC was selected for each algorithm."

That is two leaking steps, not one, and they are worth separating:

- **L1, the ranking.** A Relief importance is built from each sample's nearest same-class and nearest
  other-class neighbours, so a ranking fitted on all 6181 participant-weeks uses the labels of the weeks every
  fold later holds out. The authors say so themselves in the limitations: "feature ranking was performed on the
  entire dataset prior to cross-validation to ensure a consistent feature set across folds. While pragmatic,
  this approach introduces a risk of data leakage and potential overfitting."
- **L6, the number of features.** The subset size is not a fixed setting: it is the value that maximises the
  average AUC *of the cross-validation that is then reported*, over as many candidates as there are features
  (257 for the primary pool). The hyperparameter grid search and the choice between the Relief and the LASSO
  ranking are scored the same way, with no outer loop, so the published figure is the maximum of several
  hundred estimates of the same quantity.

Evidence level E1: the text states the order, and the released supplementary tables contain the resulting
ranking, which this audit reproduces exactly (below). No code for this pipeline was released — the cited
repository is for the authors' companion architectures — and none was needed.

Two things in this paper are *not* leaks and are recorded as such. The oversampling is a tuned step of an
imbalanced-learn pipeline ("sampler: ADASYN()" in Supplementary Material Section 5), i.e. refitted inside each
training fold. The 0-1 scaling and the fixed fills use nothing from other samples.

## The implementation is pinned, not guessed

The paper names only "Relief". skrebate's `ReliefF` with its default settings — `n_neighbors=100`,
`discrete_threshold=10` — applied to the released matrices as float64 reproduces the authors' own published
ranking exactly: all 39 ranks of the class 1 pool (Supplementary Table 15) and the first 208 ranks of the class
1-3 pool (Supplementary Table 16, the longest list the PDF's page breaks leave recoverable). That is a strong
identification: it fixes the one step this audit moves, so conditions A and B differ in *when* the step is
fitted and in nothing else. Two wrong turns are worth recording, because both looked like a failure to
reproduce: `n_neighbors=10` gives a ranking uncorrelated with the published one (Spearman -0.09), and casting
the matrix to float32 reorders the class 1-3 ranking after about twenty features.

skrebate scores one (sample, feature) pair per Python call — 1.6 million calls for the primary pool, nine
tenths of its running time — which is too slow to refit inside every fold. `studies/P0783/pipeline.py`
therefore overrides two of its methods, the neighbour search and the scoring, with array computations of the
same quantities, leaving the feature typing and the distance matrix to skrebate. `tests/test_P0783.py` checks
that the neighbour sets are identical and the importances agree to 1e-12, and the published order above is
reproduced by the fast version; it is a speed change only.

## Reproduction of the published number (condition A0)

Condition A0 is the paper's own procedure: Relief on every row, then one stratified 10-fold run per feature
count, the reported figure being the best of the sweep.

| pool | what the paper reports | source | A0 here |
|---|---|---|---|
| class 1 (39 features) | Relief-AUC 0.765169092, all 39 features | Suppl. Table 15 | **0.7632** at k=39 (fold mean 0.7628 +/- 0.034) |
| class 1-3 (257 features) | Relief-AUC 0.7733, 208 features | Suppl. Table 16 | **0.7647** at k=209; best of the sweep 0.7685 at k=230 |
| class 1 | AUC 0.781 +/- 0.016 after tuning | abstract | not reproduced: the grid is not printed |
| class 1-3 | AUC 0.784 +/- 0.014 after tuning | abstract | not reproduced: the grid is not printed |

So the stage that is fully specified reproduces to within 0.2 and 0.9 percentage points — **reproduced** by the
plan's rule. The published value P of 0.784 is the figure after a hyperparameter search whose grid appears
nowhere (Supplementary Material Section 5 prints the winning values, not the ranges), so the directly
comparable quantity is the default-hyperparameter Relief-AUC, and that is what conditions A, B and the per-step
conditions use throughout.

## What the correction changes

<!--RESULTS-->

## Claims

The paper makes a performance-level claim ("Model performance (AUC = 0.784 +/- 0.014) showed moderate
improvement compared to previous RRI prediction modeling") and a ranking claim ("Random forest achieved the
best performance ... which was significantly higher (q < 0.05) than most other algorithms"). Only the first is
re-tested here; the between-algorithm ranking would need all fourteen algorithms re-run and is out of scope.

## What could not be done

- The **tuned** figure (0.784) cannot be recomputed: the hyperparameter grid is not printed
  (`METHOD_UNDERSPECIFIED`). The parallel LASSO ranking and the choice between the two subsets are likewise not
  reproduced.
- The released matrices are **already imputed and already scaled to 0-1**, both over the whole cohort, so those
  two whole-dataset steps cannot be moved inside a fold with the public data (`RAW_MISSING`, scoped to them).
  They are a second, smaller leak than the one measured here; the measured step has its input intact.
- A sample is a **participant-week**, and the 6181 weeks come from 142 runners, but the reported evaluation is
  a plain stratified 10-fold split of the weeks: roughly nine tenths of every test week's own runner's other
  weeks sit in the training part. No participant identifier is released, so a grouped split cannot be built
  from the public data. This is not one of L1-L6 and is not measured here, but it is likely to matter more than
  either step that is.
- Repetitions are fewer than the plan's 20 (`COMPUTE`): one Relief ranking of the 257-feature table costs about
  two CPU-minutes even after the rewrite above, and condition B needs 40 of them per repetition. The repeated
  conditions also search a coarse grid of feature counts rather than all 257; the fine grid is used for the
  single A0 sweep. Both choices apply identically to every condition.
