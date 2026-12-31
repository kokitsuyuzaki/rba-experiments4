# N0203: per-fold recomputation of the two steps that need R.
#
#   sva_infold   the SVA batch correction fitted on the fold's training samples only, with the
#                held-out samples placed in the same space by frozen SVA (fsva, Parker et al. 2014).
#                This is the only published out-of-sample extension of SVA; KnowSeq itself has none,
#                because batchEffectRemoval(method="sva") corrects every sample at once using a design
#                matrix built from every sample's class label.
#   genes        the fold's own gene signature: KnowSeq DEGsExtraction (limma multiclass, p < 0.001,
#                lfc = 2, cov = 2) followed by featureSelection(mode = "mrmr"), top 3, computed twice:
#                once on the all-sample corrected matrix and once on sva_infold.
#
# n.sv is fixed to the value num.sv() returned on the full matrix; recomputing it per fold is far too
# slow on this machine and the paper does not state a value.  Recorded as an assumption.
suppressMessages({library(sva); library(KnowSeq); library(praznik)})
OUT <- "/data/rba4/processed/N0203"
rd <- function(name, nr, nc) {
  con <- file(file.path(OUT, name), "rb"); v <- readBin(con, "numeric", nr * nc, size = 4); close(con)
  matrix(v, nr, nc)
}
genes <- readLines(file.path(OUT, "genes.txt"))
samps <- readLines(file.path(OUT, "samples.txt"))
labels <- readLines(file.path(OUT, "labels.txt"))
NSV <- as.integer(readLines(file.path(OUT, "n_sv.txt")))
Q <- rd("quality_matrix.f32", length(genes), length(samps))
B <- rd("batch_matrix.f32", length(genes), length(samps))
rownames(Q) <- genes; colnames(Q) <- samps; rownames(B) <- genes; colnames(B) <- samps
cond <- as.factor(labels)
mod <- model.matrix(~cond); mod0 <- model.matrix(~1, data = data.frame(cond))

sig3 <- function(M, tr) {
  d <- DEGsExtraction(M[, tr], labels[tr], lfc = 2, pvalue = 0.001, cov = 2)
  dm <- d$DEG_Results$DEGs_Matrix
  ml <- t(dm)
  r <- featureSelection(ml, labels[tr], mode = "mrmr", vars_selected = colnames(ml))
  list(degs = rownames(dm), top = colnames(ml)[r][seq_len(min(3, length(r)))])
}

folds <- read.table(file.path(OUT, "folds.tsv"), sep = "\t", header = TRUE)
# optional "first last" arguments so that several processes can share the folds
args <- as.integer(commandArgs(trailingOnly = TRUE))
rows <- if (length(args) == 2) seq(args[1], min(args[2], nrow(folds))) else seq_len(nrow(folds))
if (rows[1] == 1) {
  all_sig <- sig3(B, seq_along(samps))
  writeLines(all_sig$degs, file.path(OUT, "degs_all_samples.txt"))
  writeLines(all_sig$top, file.path(OUT, "mrmr_top3_all_samples.txt"))
  cat("all-sample DEGs:", length(all_sig$degs), "top3:", all_sig$top, "\n")
}

for (i in rows) {
  seed <- folds$seed[i]; fold <- folds$fold[i]
  tr <- as.integer(strsplit(folds$train[i], ",")[[1]]) + 1L                 # python 0-based
  tag <- sprintf("s%d_f%d", seed, fold)
  t0 <- Sys.time()
  so <- sva(Q[, tr], mod[tr, ], mod0[tr, , drop = FALSE], n.sv = NSV)
  fs <- fsva(Q[, tr], mod[tr, ], so, Q[, -tr])
  M <- matrix(0, nrow(Q), ncol(Q), dimnames = dimnames(Q))
  M[, tr] <- fs$db; M[, -tr] <- fs$new
  con <- file(file.path(OUT, paste0("sva_", tag, ".f32")), "wb")
  writeBin(as.vector(M), con, size = 4); close(con)
  a <- sig3(B, tr); b <- sig3(M, tr)
  writeLines(c(paste(a$top, collapse = "\t"), paste(b$top, collapse = "\t"),
               paste(length(a$degs), length(b$degs), sep = "\t")),
             file.path(OUT, paste0("sig_", tag, ".txt")))
  cat(tag, "secs", round(as.numeric(Sys.time() - t0, units = "secs"), 1),
      "| from all-sample sva:", a$top, "| from in-fold sva:", b$top, "\n")
  flush.console()
}
cat("folds done\n")
