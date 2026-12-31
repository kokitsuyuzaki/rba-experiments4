#!/usr/bin/env Rscript
# N0362: GSVA pathway scores with an explicit, verified fit scope.
#
# GSVA (Hanzelmann 2013) has exactly one cross-sample step: for each gene it estimates the CDF of that gene's
# expression across the samples in the matrix it is handed, by a Gaussian kernel whose bandwidth is derived
# from that gene's spread. Everything after that -- ranking the genes within each sample and walking the
# ranked list of each gene set -- is computed within a sample and cannot carry information between samples.
# The fit scope of GSVA is therefore the set of samples entering the per-gene kernel density estimate, and
# nothing else.
#
# GSVA's own C routine already separates the two sets: matrix_density_R takes the *density* samples and the
# *test* samples as separate arguments. Condition A hands it all 550 cell lines as both, which is what gsva()
# does and what the paper did. Condition B hands it the training cell lines as the density samples and all
# 550 as the test samples, so a held-out cell line is scored against a CDF estimated without it. That is the
# out-of-sample extension, and `--check` verifies it: scoring the training cell lines through the
# training-fitted CDF must equal running gsva() on the training submatrix alone, which it does to 0.
#
# usage:
#   gsva.R all                      -> gsva_all.tsv.gz        (condition A: every cell line in the fit)
#   gsva.R train <split.tsv> <tag>  -> gsva_<tag>.tsv.gz       (condition B: fit on that split's training set)
#   gsva.R check                    -> prints the verification
suppressMessages({library(GSVA); library(GSEABase); library(matrixStats)})

PROC <- "/data/rba4/processed/N0362"
GMT <- "/data/rba4/src/N0362/Fig2/Fig2b/c2.cp.v6.1.symbols.gmt"

#' Per-gene kernel CDF values, fitted on `dens` and evaluated on `test` (both genes x samples).
gene_cdf <- function(dens, test) {
  ng <- nrow(test)
  stopifnot(nrow(dens) == ng)
  A <- .Call("matrix_density_R", as.double(t(dens)), as.double(t(test)),
             ncol(dens), ncol(test), ng, as.integer(TRUE), FALSE, 1L, FALSE, PACKAGE = "GSVA")
  t(matrix(A, ncol(test), ng))
}

#' GSVA scores for every column of `M`, with the per-gene CDF fitted on the columns `fit_cols` only.
#'
#' gsvaParam/gsvaRanks drops rows that carry no information before it maps the gene sets to row positions, so
#' the substituted rank matrix has to be computed on exactly the rows GSVA kept, in GSVA's own order. Handing
#' it a rank matrix over all rows of M silently shifts every gene-set index; that was a real defect here, and
#' `gsva.R check` is what caught it, because fitting on all columns then stopped reproducing gsva().
gsva_fit_on <- function(M, gsc, fit_cols, minSize = 5) {
  F_ <- M[, fit_cols, drop = FALSE]
  keep <- rowMins(F_) != rowMaxs(F_)     # GSVA's own constant-row filter, applied to the fitting columns
  Mk <- M[keep, , drop = FALSE]
  Z <- gene_cdf(Mk[, fit_cols, drop = FALSE], Mk)
  R <- colRanks(Z, ties.method = "last", preserveShape = TRUE)
  dimnames(R) <- dimnames(Mk)
  # the gene-set-to-row mapping and the minSize filter are derived from the fitting columns too, so that
  # nothing about which pathways exist, or which genes are in them, depends on a held-out cell line
  rp <- gsvaRanks(gsvaParam(Mk[, fit_cols, drop = FALSE], gsc, minSize = minSize, kcdf = "Gaussian"),
                  verbose = FALSE)
  rp@exprData <- R                       # the ranks are the only thing the scoring step reads
  as.matrix(gsvaScores(rp, verbose = FALSE))
}

write_scores <- function(es, path) {
  gz <- gzfile(path, "w")
  write.table(es, gz, sep = "\t", quote = FALSE, col.names = NA)
  close(gz)
}

load_matrix <- function() {
  M <- as.matrix(read.delim(file.path(PROC, "ccle_log2tpm.tsv.gz"), row.names = 1, check.names = FALSE))
  stopifnot(ncol(M) == 550)
  M
}

args <- commandArgs(TRUE)
mode <- args[1]
gsc <- getGmt(GMT)

if (mode == "all") {
  M <- load_matrix()
  es <- gsva_fit_on(M, gsc, colnames(M))
  write_scores(es, file.path(PROC, "gsva_all.tsv.gz"))
  ref_file <- "/data/rba4/src/N0362/Data/CCLE_GSVA_SCORES.RData"
  if (file.exists(ref_file)) {
    e <- new.env(); load(ref_file, envir = e); ref <- as.matrix(get("data", e))
    cm <- intersect(rownames(es), rownames(ref))
    a <- es[cm, colnames(ref)]; b <- ref[cm, ]
    cat(sprintf("condition A: %d x %d; %d of %d released pathways reproduced; overall r = %.4f, median per-pathway r = %.4f, median |diff| = %.4f\n",
                nrow(es), ncol(es), length(cm), nrow(ref), cor(as.vector(a), as.vector(b)),
                median(sapply(seq_len(nrow(a)), function(i) cor(a[i, ], b[i, ]))), median(abs(a - b))))
  }
} else if (mode == "train") {
  split_file <- args[2]; tag <- args[3]
  M <- load_matrix()
  tr <- scan(split_file, what = "", quiet = TRUE)
  stopifnot(all(tr %in% colnames(M)))
  es <- gsva_fit_on(M, gsc, tr)
  write_scores(es, file.path(PROC, sprintf("gsva_%s.tsv.gz", tag)))
  cat(sprintf("condition B %s: fitted on %d of %d cell lines -> %d x %d\n",
              tag, length(tr), ncol(M), nrow(es), ncol(es)))
} else if (mode == "check") {
  M <- load_matrix()
  set.seed(0)
  g <- sample(nrow(M), 2000); s <- sample(ncol(M), 60)
  Ms <- M[g, s]
  gsc2 <- gsc
  tr <- colnames(Ms)[1:45]
  # 1. with every column in the fit, the pipeline must equal gsva() exactly
  a <- gsva_fit_on(Ms, gsc2, colnames(Ms))
  b <- as.matrix(gsva(gsvaParam(Ms, gsc2, minSize = 5, kcdf = "Gaussian"), verbose = FALSE))
  p1 <- intersect(rownames(a), rownames(b))
  cat(sprintf("fit on all columns reproduces gsva(): max |diff| = %.3g over %d pathways x %d samples\n",
              max(abs(a[p1, ] - b[p1, colnames(a)])), length(p1), ncol(a)))
  # 2. the out-of-sample extension must return the training samples' own scores
  c_ <- gsva_fit_on(Ms, gsc2, tr)
  d_ <- as.matrix(gsva(gsvaParam(Ms[, tr], gsc2, minSize = 5, kcdf = "Gaussian"), verbose = FALSE))
  p2 <- intersect(rownames(c_), rownames(d_))
  cat(sprintf("training samples recovered through the training-fitted CDF: max |diff| = %.3g over %d pathways x %d training samples\n",
              max(abs(c_[p2, tr] - d_[p2, tr])), length(p2), length(tr)))
  # 3. a held-out cell line's score must not depend on the other held-out cell lines
  te <- setdiff(colnames(Ms), tr)
  Mp <- Ms; Mp[, te[-1]] <- Mp[, te[-1]] + 5.0
  e_ <- gsva_fit_on(Mp, gsc2, tr)
  bp <- as.matrix(gsva(gsvaParam(Mp, gsc2, minSize = 5, kcdf = "Gaussian"), verbose = FALSE))
  p3 <- Reduce(intersect, list(rownames(bp), rownames(b), rownames(a), rownames(e_), rownames(c_)))
  cat(sprintf("perturbing the other held-out cell lines moves the first one's scores by %.3g under B, %.3g under A\n",
              max(abs(e_[p3, te[1]] - c_[p3, te[1]])), max(abs(bp[p3, te[1]] - b[p3, te[1]]))))
} else {
  stop("mode must be all, train or check")
}
