"""S001 (doi:10.3390/genes11121493): why no out-of-sample extension exists, checked two ways.

This is NOT a conditions run. The paper's cross-validated quantity cannot be recomputed with any stage moved
inside the fold (reason code NO_OOS_EXTENSION, see meta.yaml and notes.md), so there are no A and B to compare.
What can be checked, and is checked here, is the claim that makes the correction undefinable:

  (1) Arithmetic on the paper's own published confusion matrices. Table 8 (the TD-based pipeline, leave-one-out)
      and Table 7 (random forest, out-of-bag) are transcribed verbatim from the article's HTML tables. If the
      discriminant feature u(1,j) u(2,k) u(3,m) carries the tissue index k, the TD pipeline cannot put a sample
      on the wrong side of the tumour/normal split, whereas a classifier that has to learn that split from the
      data can. Both error rates printed in the captions are recomputed as a transcription check.

  (2) The algebra of the tissue mode. For the real dataset the tensor is x(i,j,k,m) in R^(N x 24 x 2 x 3): mode
      k has exactly two levels, tumour and normal prostate. The mode-k factor of an HOSVD is then a 2 x 2
      orthogonal matrix, so its second column has one positive and one negative entry; and for a non-negative
      tensor the leading factors of the other modes are of one sign. The feature therefore has the sign of the
      tissue label by construction, for any data whatever. This is verified numerically on random non-negative
      tensors of the paper's exact shape - a property of the construction, not a performance estimate, and no
      sample of any kind is classified here.
"""
import json
from pathlib import Path
import numpy as np

OMICS = ["AR", "ATAC", "FOXA1", "H3K27AC", "H3K27me3", "H3K4me3", "HOXB13", "K4me2"]
CLASSES = [f"{o}_{t}" for o in OMICS for t in ("N", "T")]          # row and column order of Tables 7 and 8

# Table 8: "Confusion matrix for LDA using u1ju2ku3m given by TD applied to 1447 genomic regions selected by
# TD-based unsupervised FE applied to the real dataset. N: normal prostate, T: tumor. The error rate is 37.5%."
TABLE8 = {
    "AR_N":       [0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    "AR_T":       [0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    "ATAC_N":     [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    "ATAC_T":     [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0],
    "FOXA1_N":    [0, 0, 0, 0, 9, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0],
    "FOXA1_T":    [0, 0, 0, 0, 0, 9, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0],
    "H3K27AC_N":  [0, 0, 2, 0, 0, 0, 25, 0, 0, 0, 1, 0, 2, 0, 0, 0],
    "H3K27AC_T":  [0, 0, 0, 2, 0, 0, 0, 25, 0, 0, 0, 1, 0, 2, 0, 0],
    "H3K27me3_N": [0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0],
    "H3K27me3_T": [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0],
    "H3K4me3_N":  [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0],
    "H3K4me3_T":  [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0],
    "HOXB13_N":   [0, 0, 0, 0, 4, 0, 2, 0, 0, 0, 0, 0, 6, 0, 0, 0],
    "HOXB13_T":   [0, 0, 0, 0, 0, 4, 0, 2, 0, 0, 0, 0, 0, 6, 0, 0],
    "K4me2_N":    [0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "K4me2_T":    [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0],
}
# Table 7: "Confusion matrix for RF applied to the real dataset. ... The error rate is 35%."
TABLE7 = {
    "AR_N":       [5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "AR_T":       [0, 0, 0, 0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    "ATAC_N":     [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "ATAC_T":     [0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "FOXA1_N":    [1, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0],
    "FOXA1_T":    [0, 0, 0, 0, 4, 5, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0],
    "H3K27AC_N":  [0, 0, 0, 0, 0, 0, 26, 4, 0, 0, 0, 0, 0, 0, 0, 0],
    "H3K27AC_T":  [0, 0, 0, 0, 0, 0, 6, 24, 0, 0, 0, 0, 0, 0, 0, 0],
    "H3K27me3_N": [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0],
    "H3K27me3_T": [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0],
    "H3K4me3_N":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0],
    "H3K4me3_T":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0],
    "HOXB13_N":   [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 9, 1, 0, 0],
    "HOXB13_T":   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0],
    "K4me2_N":    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],
    "K4me2_T":    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0],
}
# Table 2, "Sumary of real dataset": number of multiomics measurement groups per assay; 2 tissues, 3 replicates
GROUPS = {"AR": 2, "FOXA1": 4, "HOXB13": 4, "H3K27AC": 10, "H3K27me3": 1, "H3K4me3": 1, "K4me2": 1, "ATAC": 1}


def read_table(t):
    return np.array([t[c] for c in CLASSES], int)


def summarise(name, t, caption_error):
    M = read_table(t)
    n = int(M.sum())
    correct = int(np.trace(M))
    tissue = np.array([c.endswith("_T") for c in CLASSES])
    omics = np.array([c.rsplit("_", 1)[0] for c in CLASSES])
    tissue_wrong = int(sum(M[i, j] for i in range(16) for j in range(16) if tissue[i] != tissue[j]))
    omics_wrong = int(sum(M[i, j] for i in range(16) for j in range(16) if omics[i] != omics[j]))
    expected_rows = {c: 3 * GROUPS[c.rsplit("_", 1)[0]] for c in CLASSES}
    # swapping N for T in both the row and the column index: a matrix that is invariant under this has made the
    # same measurement-group mistakes in the two tissues and no tissue mistake at all
    swap = np.array([CLASSES.index(c[:-1] + ("T" if c.endswith("N") else "N")) for c in CLASSES])
    mirrored = M[np.ix_(swap, swap)]
    return dict(table=name, n_samples=n, correct=correct, error_rate=round(1 - correct / n, 4),
                invariant_under_swapping_the_two_tissues=bool(np.array_equal(M, mirrored)),
                cells_differing_under_that_swap=int((M != mirrored).sum()),
                caption_error_rate=caption_error, error_rate_matches_caption=abs((1 - correct / n) - caption_error) < 0.005,
                tissue_errors=tissue_wrong, tissue_error_rate=round(tissue_wrong / n, 4),
                measurement_group_errors=omics_wrong,
                row_sums_match_table_2=all(int(M[i].sum()) == expected_rows[c] for i, c in enumerate(CLASSES)))


def tissue_mode_sign(shape=(4000, 24, 2, 3), trials=20, seed=0):
    """HOSVD factors of a non-negative tensor: does the feature's sign encode the tissue index?

    Mode order follows the paper: (i=genomic region, j=measurement group, k=tissue, m=replicate). The feature of
    sample (j,k,m) is the product u(l1=1,j) u(l2=2,k) u(l3=1,m) used in Table 8, i.e. the first singular vector of
    the measurement-group mode, the SECOND of the tissue mode (the paper's u2k, "the distinction between a tumor
    (k=1) and normal prostate (k=2)") and the first of the replicate mode.
    """
    g = np.random.default_rng(seed)
    rows = []
    for t in range(trials):
        # non-negative, with an arbitrary group / tissue / replicate structure plus noise; the paper's values are
        # read counts averaged over 25,000 bp windows, so they are non-negative
        X = np.abs(g.lognormal(0, 1, shape) * (1 + g.normal(0, .3, (1, shape[1], 1, 1))
                                               + g.normal(0, .3, (1, 1, shape[2], 1))
                                               + g.normal(0, .1, (1, 1, 1, shape[3]))))
        U = []
        for mode in range(4):
            A = np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)
            if A.shape[0] <= A.shape[1]:
                U.append(np.linalg.svd(A, full_matrices=False)[0])
            else:
                U.append(np.linalg.svd(A.T, full_matrices=False)[2].T)
        u_j, u_k, u_m = U[1][:, 0], U[2][:, 1], U[3][:, 0]
        feat = np.einsum("j,k,m->jkm", u_j, u_k, u_m)
        rows.append(dict(
            tissue_vector=[round(float(v), 6) for v in u_k],
            tissue_entries_have_opposite_sign=bool(u_k[0] * u_k[1] < 0),
            group_vector_single_signed=bool(np.all(u_j > 0) or np.all(u_j < 0)),
            replicate_vector_single_signed=bool(np.all(u_m > 0) or np.all(u_m < 0)),
            # every sample of tissue k=0 on one side of zero and every sample of k=1 on the other
            feature_sign_separates_tissue=bool(np.all(np.sign(feat[:, 0, :]) == np.sign(feat[0, 0, 0]))
                                               and np.all(np.sign(feat[:, 1, :]) == -np.sign(feat[0, 0, 0]))),
        ))
    return rows


def main():
    out = {
        "published_confusion_matrices": [summarise("Table 8 (TD-based unsupervised FE + LDA, leave-one-out)", TABLE8, 0.375),
                                         summarise("Table 7 (random forest, out-of-bag)", TABLE7, 0.35)],
        "tissue_mode_sign_check": tissue_mode_sign(),
    }
    s = out["tissue_mode_sign_check"]
    out["tissue_mode_sign_check_summary"] = {k: int(sum(r[k] for r in s)) for k in s[0] if k != "tissue_vector"}
    out["tissue_mode_sign_check_trials"] = len(s)
    out["tissue_mode_sign_check"] = s[:3]
    Path(__file__).with_name("structure_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
