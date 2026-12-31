"""N0422 (doi:10.1093/molbev/msag183): the SVD bi-cross-validation of the 774 x 12 yeast fitness matrix.

The analysis is a matrix decomposition, so section 9 of the instructions governs it. What follows states the
out-of-sample extension explicitly, because that is the thing a reader has to be able to check.

Geometry
--------
F is 774 mutants (rows) x 12 drug environments (columns). The paper trains on the 8 single-drug environments
and tests in the 4 double-drug environments; in each iteration 100 mutants are the training mutants and the
remaining 674 are held out. That gives the four blocks of Owen & Perry (2009), in the paper's own lettering:

                        test environments (4)      training environments (8)
    test mutants (674)        A                           B
    train mutants (100)       C                           D

`SVD is applied to the training submatrix (submatrix D)`. No centring and no scaling is applied anywhere -
neither the text nor the released `tools_redeveloped_kinsler.py` subtracts a mean or divides by a standard
deviation, and the released input file is named `notnorm_svd.csv`. The fitted quantities are therefore the
right singular vectors V (environment loadings) and the singular values s of D alone.

Out-of-sample extension
-----------------------
With D = U s V^T and D_k its rank-k truncation, the paper predicts

    A_hat = B (D_k)^+ C     where (D_k)^+ = V_k diag(1/s_k) U_k^T

which factors into exactly the two fixed maps section 9 asks to be named:

    1. a held-out mutant's row b (its fitness in the 8 *training* environments, which is observed for every
       mutant) is carried into the training representation by the fixed linear map  V_k diag(1/s_k).
       There is no centring and no scaling to carry, because the decomposition fitted none. The coordinates
       of a held-out mutant are its least-squares coordinates in the span of V_k: argmin_z ||b - z s_k V_k^T||
       is b V_k diag(1/s_k), since V_k has orthonormal columns.
    2. those coordinates are mapped to the 4 held-out environments by  U_k^T C, the least-squares loading of
       each latent dimension onto each test environment, estimated from the 100 *training* mutants' own
       measured fitness in those environments. No held-out mutant's test-environment value enters it.

`recovers_training_coordinates` verifies the first map on known training samples, as section 9 requires: a
training mutant's own row of D, pushed through V_k diag(1/s_k), returns its row of U_k exactly, because the
rank-k residual of D lies in the orthogonal complement of V_k. The check is exact to floating point, not
approximate, and `test_N0422.py` asserts it.

Rank selection
--------------
The leak is here and nowhere else. The paper writes, under `Choosing the optimal number of phenotypic
dimensions`: "In each iteration, we chose the number of latent phenotypic dimensions (r) that minimized the
MSE on the fitness predictions", and then, in the same paragraph, "Because this rank is chosen from the same
held-out predictions used to summarize performance, these values should be interpreted as best-rank held-out
performance for this matrix rather than as a fully prospective rank-selection procedure." The released code
does the same thing: `find_best_rank(all_predictions, A, best_rank_metric='mse')` compares every rank's
prediction against block A, the block whose R2 is then reported.

The rules implemented here are, in the vocabulary of the plan:

  rank_oracle     argmin over k of the MSE against block A                     (condition A: the paper's own)
  rank_inner      argmin over k of the MSE of an inner bi-cross-validation     (condition B)
                  carried out inside D alone: hold out `hold_env` of the
                  training environments and a fraction `hold_mut` of the
                  training mutants, average the per-entry squared error over
                  `reps` random inner splits, take the best k
  rank_var95      the smallest k whose singular values carry 95% of the        (an alternative corrected arm)
                  squared Frobenius norm of D - the rule the paper itself
                  uses on the full matrix ("the number of phenotypic
                  dimensions needed to explain at least 95% of the observed
                  variation in fitness")

A structural limit of any honest rule here, recorded in notes.md: an inner split of D can only hold out
single-drug environments, because the double-drug environments are not in D. A prospective rank is therefore
selected for extrapolation to a *new concentration of a known drug*, while the reported R2 measures
extrapolation to a *combination of two drugs*. No training-only procedure can close that gap, and it is a
property of the paper's design rather than of the correction.
"""
from __future__ import annotations

import numpy as np

#: the 8 single-drug environments the SVD is trained on, in the released notebook's own order
TRAIN_ENV = ["No Drug", "DMSO", "Low Rad", "Med Rad", "High Rad", "Low Flu", "Med Flu", "High Flu"]
#: the 4 double-drug environments whose fitness is predicted
TEST_ENV = ["HRHF", "HRLF", "LRHF", "LRLF"]
#: the single-drug environments each double-drug environment combines, for the simple baseline (condition D).
#: HR/LR are 15 and 5 uM radicicol, which the single-drug naming calls Med Rad and Low Rad; HF/LF are 8 and
#: 4 ug/ml fluconazole, i.e. High Flu and Low Flu. Read off the paper's own concentrations:
#: "HRHF (15 uM Rad + 8 ug/ml Flu), HRLF (15 uM Rad + 4 ug/ml Flu), LRHF (5 uM Rad + 8 ug/ml Flu), and
#: LRLF (5 uM Rad + 4 ug/ml Flu)".
COMPONENTS = {"HRHF": ("Med Rad", "High Flu"), "HRLF": ("Med Rad", "Low Flu"),
              "LRHF": ("Low Rad", "High Flu"), "LRLF": ("Low Rad", "Low Flu")}


def blocks(F, train_mut, test_mut, train_env, test_env):
    """The four submatrices of Owen & Perry (2009), in the paper's lettering."""
    A = F[np.ix_(test_mut, test_env)]
    B = F[np.ix_(test_mut, train_env)]
    C = F[np.ix_(train_mut, test_env)]
    D = F[np.ix_(train_mut, train_env)]
    return A, B, C, D


def fit_basis(D):
    """The fitted part of the decomposition: environment directions V, singular values s, mutant scores U."""
    U, s, Vt = np.linalg.svd(np.asarray(D, float), full_matrices=False)
    return U, s, Vt.T


def project(rows, V, s, k):
    """Coordinates of any mutant's training-environment row in the rank-k training basis.

    The fixed map of step 1 above. `rows` is (n, n_train_env); the result is (n, k). No centring and no
    scaling, because the decomposition fitted none.
    """
    return np.asarray(rows, float) @ V[:, :k] / s[:k]


def recovers_training_coordinates(D, k, tol=1e-8):
    """Section 9's check: the projection returns a *training* mutant's own rank-k coordinates.

    Returns the largest absolute discrepancy between `project(D, ...)` and the rows of U_k that the
    decomposition itself produced. Exact to floating point for every k.
    """
    U, s, V = fit_basis(D)
    err = np.abs(project(D, V, s, k) - U[:, :k]).max()
    assert err < tol, f"projection does not recover the training coordinates at rank {k}: {err:.3g}"
    return float(err)


def predict_ranks(F, train_mut, test_mut, train_env, test_env):
    """A_hat for every rank 1..min(n_train_env, n_train_mut), plus the true block A.

    A_hat[k] = B (D_k)^+ C, written as (B V_k / s_k) (U_k^T C): the held-out mutants' coordinates times the
    latent dimensions' loadings onto the test environments.
    """
    A, B, C, D = blocks(F, train_mut, test_mut, train_env, test_env)
    U, s, V = fit_basis(D)
    out = {}
    for k in range(1, min(len(train_env), len(train_mut)) + 1):
        out[k] = project(B, V, s, k) @ (U[:, :k].T @ C)
    return A, out, (U, s, V)


def rank_oracle(A, preds):
    """The paper's rule: the rank with the lowest MSE against the reported held-out block."""
    ks = sorted(preds)
    return ks[int(np.argmin([np.mean((preds[k] - A) ** 2) for k in ks]))]


def rank_var95(D, frac=0.95):
    """The smallest rank whose singular values carry `frac` of the squared Frobenius norm of D."""
    s = np.linalg.svd(np.asarray(D, float), compute_uv=False)
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(c, frac) + 1)


def rank_inner(F, train_mut, train_env, rng, hold_env=3, hold_mut=0.5, reps=20):
    """Condition B's rule: an inner bi-cross-validation carried out inside submatrix D alone.

    `hold_env` of the training environments and a `hold_mut` fraction of the training mutants are held out,
    the same estimator is fitted on what is left, and the per-entry squared error of the inner held-out block
    is averaged over `reps` random inner splits. Nothing outside D is read, so no held-out mutant and no
    double-drug environment can reach the choice.

    The searchable range is 1..(n_train_env - hold_env); with the paper's 8 training environments and
    hold_env = 3 that is 1..5, which contains the rank the paper's own rule picks most often (4).
    """
    train_env = np.asarray(train_env)
    train_mut = np.asarray(train_mut)
    kmax = len(train_env) - hold_env
    sse = np.zeros(kmax)
    cnt = np.zeros(kmax)
    for _ in range(reps):
        pe = rng.permutation(len(train_env))
        i_te = np.sort(train_env[pe[:hold_env]])
        i_tr = np.sort(train_env[pe[hold_env:]])
        pm = rng.permutation(len(train_mut))
        h = int(round(hold_mut * len(train_mut)))
        m_te = np.sort(train_mut[pm[:h]])
        m_tr = np.sort(train_mut[pm[h:]])
        if len(m_tr) < 1 or len(m_te) < 1:
            continue
        a, pr, _ = predict_ranks(F, m_tr, m_te, i_tr, i_te)
        for k in pr:
            if k <= kmax:
                sse[k - 1] += np.mean((pr[k] - a) ** 2)
                cnt[k - 1] += 1
    m = np.where(cnt > 0, sse / np.maximum(cnt, 1), np.inf)
    return int(np.argmin(m) + 1)


def baseline(F, env_index, rule="mean"):
    """Condition D: a double-drug environment predicted from its two single-drug components.

    "SVD-based models also outperform simpler approaches in which fitness in a double-drug environment is
    predicted by adding or averaging fitness across the corresponding single-drug conditions" - Results.
    Both spellings are returned by `rule`.
    """
    out = np.zeros((F.shape[0], len(TEST_ENV)))
    for j, e in enumerate(TEST_ENV):
        a, b = (F[:, env_index[c]] for c in COMPONENTS[e])
        out[:, j] = (a + b) / 2 if rule == "mean" else a + b
    return out
