# N0422 — the SVD rank chosen on the block whose R² is reported

doi:10.1093/molbev/msag183 · 774 adaptive yeast lineages × 12 antifungal environments · OSF pxyv9

## What the paper does, and where the single leak is

The analysis is a bi-cross-validation in the sense of Owen & Perry (2009). The 774 × 12 fitness matrix is cut
into four blocks: 100 training mutants × 8 single-drug environments (D), the same mutants in the 4 double-drug
environments (C), the 674 held-out mutants in the 8 training environments (B), and those mutants in the 4
double-drug environments (A). SVD is fitted on D, and A is predicted as `A_hat = B (D_k)⁺ C`. One hundred
iterations resample the 100 training mutants; each mutant's prediction is the average over the iterations in
which it was held out; R² is then computed per double-drug environment.

**The decomposition itself is done correctly.** Nothing from a held-out mutant and nothing from a double-drug
column reaches the fitted basis. `test_held_out_mutants_never_enter_the_fitted_basis` zeroes every held-out row
and asserts that the singular values and the environment directions are bit-for-bit unchanged. This matters for
the audit's own framing: the usual decomposition leak — fitting the components on all samples — is *absent*
here.

The leak is one step and one step only: the rank. The paper says so in its own Methods, in the same paragraph,
and it is worth quoting both halves because the second is unusually candid:

> In each iteration, we chose the number of latent phenotypic dimensions ( r ) that minimized the MSE on the
> fitness predictions.

> Because this rank is chosen from the same held-out predictions used to summarize performance, these values
> should be interpreted as best-rank held-out performance for this matrix rather than as a fully prospective
> rank-selection procedure.

The released code is the same: `find_best_rank(all_predictions, A, best_rank_metric='mse')`, where `A` is the
reported block. So the classification is L4 (component selection) and L6 (selection on the reporting
evaluation) at evidence level E1 — and they are two readings of one act, not two steps. That is why there is no
C/K decomposition in this study: with a single leaking step, C_rank is B and K_rank is A, and `rba4` would not
generate them either.

## The out-of-sample extension, stated and verified

Section 9 of the instructions asks for this explicitly, so here it is in full. `A_hat = B (D_k)⁺ C` with
`(D_k)⁺ = V_k diag(1/s_k) U_kᵀ` factors into

1. **the projection of an unseen mutant**: its observed row over the eight *training* environments, times the
   fixed map `V_k diag(1/s_k)`. There is no centring and no scaling to carry, because the decomposition fitted
   none — neither the text nor the released code subtracts a mean or divides by a standard deviation, and the
   input file the notebook reads is named `notnorm_svd.csv`. Since `V_k` has orthonormal columns, this is
   exactly the least-squares coordinate vector of that mutant in the span of the training basis;
2. **the loading of each latent dimension onto the four held-out environments**, `U_kᵀ C`, estimated by least
   squares from the 100 training mutants' own measured fitness in those environments.

The verification the instructions require — that the projection recovers the training coordinates — is in
`results.json:projection_check`. A training mutant's own row of D, pushed through `V_k diag(1/s_k)`, returns its
row of `U_k` to 2.2 × 10⁻¹⁵ at every rank from 1 to 8; this is exact rather than approximate, because the rank-k
residual of D lies in the orthogonal complement of `V_k`. The same pathway applied to a training mutant
reproduces the rank-k model's own fit of its test-environment values to 2.7 × 10⁻¹⁵. `test_N0422.py` asserts
both, and also that the map is linear with no intercept (doubling a held-out row doubles its coordinates, and
the zero row maps to zero). So `NO_OOS_EXTENSION` does not apply and no substitute method was needed.

## Reproduction

A0 runs the paper's own procedure at the released notebook's own seed, 85281.

| | HRHF | HRLF | LRHF | LRLF | range |
|---|---|---|---|---|---|
| A0, averaged by barcode (the Methods text) | 0.6244 | 0.6111 | **0.4159** | **0.7043** | 42–70% |
| A0, averaged by (barcode, rank) (the notebook) | 0.6176 | 0.6015 | 0.4101 | 0.6851 | 41–69% |
| published | — | — | **0.46** | **0.71** | 46–71% |

The top endpoint lands within 0.6 pp; the bottom is 4.4 pp low, inside the plan's 5 pp band but not
comfortably. Two further published facts about the same matrix reproduce exactly: the median selected rank is 4
("The median number of dimensions selected across iterations, based on the lowest MSE, was 4") and four
dimensions carry 95% of the matrix's squared Frobenius norm. The verdict is **reproduced**; at the plan's
stricter sensitivity threshold it would be partial.

## A − B, and why it is almost nothing

Twenty repetitions, each of 100 iterations, with the same training-mutant draws in every arm.

| condition | rank rule | median rank | mean R² over the four environments |
|---|---|---|---|
| A | lowest MSE against the reported block | 4 | 0.5887 |
| **B** | **inner bi-cross-validation inside D** | **4** | **0.5872** |
| B_prop | the same, inner mutant holdout 87% | 2 | 0.5655 |
| B_var95 | 95% of D's squared Frobenius norm | 3 | 0.5763 |
| R4 | fixed at 4, chosen by nothing | 4 | 0.5877 |
| D_mean | average of the two single-drug components | — | −0.0985 |
| D_sum | sum of the two single-drug components | — | −2.0412 |

**A − B = +0.0015 R², 95% CI (+0.0006, +0.0023)** — +0.15 percentage points, inside the plan's 2 pp no-change
band and with an interval that excludes zero while being two orders of magnitude narrower than anything that
would matter. Conclusion verdict **Maintained**, and it is a genuine null rather than a verdict of last resort.

The reason is visible in the MSE-against-rank curve on block A, averaged over 2,000 iterations:

    rank    1       2       3       4       5       6       7       8
    MSE   0.4192  0.2326  0.2291  0.2223  0.2253  0.2277  0.2308  0.2364

Everything from rank 2 to rank 8 lies within 6% of the minimum. The leak lets the paper pick the bottom of a
basin that is nearly flat, so picking it honestly costs almost nothing. Fixing the rank at 4 a priori, with no
selection at all, gives 0.5877 — 0.10 pp below the oracle. The leak is real, it is admitted by the authors, and
it is worth about a tenth of a percentage point.

### The inner geometry is what moves the number, and it is reported rather than chosen

Condition B holds out 3 of the 8 training environments (8 × 4/12, rounded up: the outer split's own environment
proportion) and half of the 100 training mutants, averaged over 20 inner splits. `B_prop` instead holds out 87%
of the training mutants, the proportion the *outer* split holds out (674 of 774). That one change moves the
measured correction from +0.15 pp to +2.33 pp (95% CI +1.36, +3.25), because an inner training submatrix of 13
mutants supports only rank 2.

All four honest rules are reported above, and the primary one is named in `run.py` with its reason: a corrected
arm whose inner training set is too small to estimate the rank it is being asked to choose confounds a
nested-selection cap with the correction under test. Both numbers were seen before this paragraph was written
and neither was chosen to produce a particular Delta; what the spread shows is a general point for this audit,
that when the loss curve is flat the measured size of a selection leak is set mostly by how the corrected arm's
inner split is configured.

## What this changes about what can be claimed

1. **The authors' own caveat is correct and quantitatively mild.** They flag the rank selection themselves and
   decline to call it a prospective procedure. Having measured it: the reported 46–71% is not materially
   inflated by it. A paper that states a limitation and is then audited for exactly that limitation is the
   cleanest case this project has, and the honest answer is that the limitation costs 0.15 pp.
2. **A structural limit no correction can remove.** An inner split of D can only hold out *single-drug*
   environments, because the double-drug environments are not in D. Any prospective rank is therefore selected
   for extrapolation to a new concentration of a known drug, while the reported R² measures extrapolation to a
   *combination* of two drugs. The LRHF environment, where the reproduction is weakest (0.416), is the one
   where that mismatch bites hardest. This is a property of the paper's design, not of the correction, and it
   limits how far any rank-selection rule — the paper's or a corrected one — can be trusted for a genuinely new
   kind of environment.
3. **The low-dimensional claim does not rest on the leak.** The margin over the simple baselines the paper
   itself names is 0.69 in R² under A and 0.68 under B, and both baselines are worse than predicting the mean.
   Whatever the rank rule, a four-dimensional model of this matrix predicts double-drug fitness and the
   additive heuristics do not.

## Deviations from the plan

None. 20 repetitions as section 6 requires (each of the paper's own 100 iterations), full 1,000-draw paired
bootstrap, no reduction in search budget. Runtime of the whole study is about 30 seconds.
