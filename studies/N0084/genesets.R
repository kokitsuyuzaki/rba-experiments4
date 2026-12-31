### The three gene sets enONE derives with edgeR, computed on whichever libraries are passed in.
###   keep    edgeR::filterByExpr(counts, group = condition, min.count = 20)          (03_enONE.R)
###   anchor  the 1000 Drosophila spike-in genes with the largest FDR in an Enrich-vs-Input
###           likelihood-ratio test, i.e. the least significantly enriched ones            (GeneSelection.R)
###   nad     union over the three age groups of genes with logFC >= 1 and FDR < 0.05 in an
###           Enrich-vs-Input likelihood-ratio test within that age group                  (FindEnrichment)
### Deviation recorded in notes.md: the authors ran the enrichment test on the RUVg-corrected counts, this
### runs it on the filtered raw counts with edgeR's own library-size offsets.
suppressMessages(library(edgeR))
a <- commandArgs(TRUE); dir <- a[1]
d <- as.integer(readLines(file.path(dir, "counts.dim")))
X <- matrix(readBin(file.path(dir, "counts.bin"), "double", n = d[1] * d[2]), nrow = d[1], ncol = d[2])
rownames(X) <- readLines(file.path(dir, "counts.genes"))
assay <- readLines(file.path(dir, "assay"))
agegrp <- readLines(file.path(dir, "agegroup"))
condition <- paste(agegrp, assay, sep = ".")

keep <- edgeR::filterByExpr(X, group = condition, min.count = 20)
Xk <- X[keep, , drop = FALSE]
rrna <- readLines(file.path(dir, "exclude"))
Xk <- Xk[!rownames(Xk) %in% rrna, , drop = FALSE]

lrt <- function(M, grp, ref, alt) {
  y <- edgeR::DGEList(counts = round(M), group = factor(grp))
  y <- edgeR::calcNormFactors(y)
  des <- stats::model.matrix(~ 0 + factor(grp))
  colnames(des) <- levels(factor(grp))
  y <- edgeR::estimateDisp(y, des)
  fit <- edgeR::glmFit(y, des)
  ct <- rep(0, ncol(des)); ct[match(alt, colnames(des))] <- 1; ct[match(ref, colnames(des))] <- -1
  tt <- edgeR::topTags(edgeR::glmLRT(fit, contrast = ct), n = Inf)$table
  tt$GeneID <- rownames(tt)
  tt
}

sp <- grepl("^FB", rownames(Xk))
tt <- lrt(Xk[sp, , drop = FALSE], assay, "Input", "Enrich")
anchor <- head(tt[order(tt$FDR, decreasing = TRUE), ]$GeneID, 1000)

hum <- !sp & !grepl("^Syn", rownames(Xk))
nad <- c()
for (g in unique(agegrp)) {
  j <- agegrp == g
  t2 <- lrt(Xk[hum, j, drop = FALSE], assay[j], "Input", "Enrich")
  nad <- union(nad, subset(t2, logFC >= 1 & FDR < 0.05)$GeneID)
}
writeLines(rownames(Xk), file.path(dir, "keep"))
writeLines(anchor, file.path(dir, "anchor"))
writeLines(nad, file.path(dir, "nad"))
cat("kept", nrow(Xk), "anchor", length(anchor), "nad", length(nad), "\n")
