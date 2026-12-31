# N0203: the authors' KnowSeq preprocessing, rerun.  Mirrors Preprocessing_CERVIX_CORPUS_HEALTHY.Rmd
# of the released repository: class assignment from the GDC sample sheet, the same set.seed(3)
# undersampling to 300 + 300 + 25, CQN gene expression values, RNAseqQA outlier removal, and the
# all-sample SVA batch correction.  STAR counts come from the UCSC Xena GDC hub mirrors of the same
# GDC files (Xena stores log2(count + 1); 2^x - 1 is integral to 1e-10).
suppressMessages({library(data.table); library(KnowSeq); library(sva)})
OUT <- "/data/rba4/processed/N0203"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
SHEET <- Sys.glob("/data/rba4/src/N0203/x/*/Data_References/CESC_SARC_UCEC/CESC_SARC_UCEC_samplesheet.tsv")[1]

samples <- read.table(SHEET, sep = "\t", header = TRUE)
Class <- samples$Sample.Type
Class[Class == "Solid Tissue Normal"] <- "HEALTHY"
Class[Class != "HEALTHY" & samples$Project.ID == "TCGA-CESC"] <- "CERVIX_TUMOR"
Class[Class != "HEALTHY" & samples$Project.ID %in% c("TCGA-SARC", "TCGA-UCEC")] <- "CORPUS_TUMOR"
cat("downloaded per class:\n"); print(table(Class))
data.info <- data.frame(Sample = samples$Sample.ID, Project = samples$Project.ID, Class = Class)

set.seed(3)                                   # identical to the released Rmd
cervix <- data.info[data.info$Class == "CERVIX_TUMOR", ]
corpus <- data.info[data.info$Class == "CORPUS_TUMOR", ]
healthy <- data.info[data.info$Class == "HEALTHY", ]
sel <- rbind(cervix[sample(seq(1, nrow(cervix)), 300), ],
             corpus[sample(seq(1, nrow(corpus)), 300), ],
             healthy)
cat("after undersampling:\n"); print(table(sel$Class))

read_xena <- function(p) {
  d <- fread(p, sep = "\t", header = TRUE)
  g <- d[[1]]; d[, 1 := NULL]
  m <- round(2^as.matrix(d) - 1)
  rownames(m) <- g
  m
}
mats <- lapply(c("TCGA-CESC", "TCGA-UCEC", "TCGA-SARC"),
               function(p) read_xena(sprintf("/data/rba4/raw/N0203/%s.star_counts.tsv.gz", p)))
genes <- Reduce(intersect, lapply(mats, rownames))
counts <- do.call(cbind, lapply(mats, function(m) m[genes, , drop = FALSE]))
counts <- counts[, !duplicated(colnames(counts))]
cat("xena matrix:", dim(counts), "\n")
miss <- setdiff(sel$Sample, colnames(counts))
cat("selected samples absent from Xena:", length(miss), "\n")
sel <- sel[sel$Sample %in% colnames(counts), ]
countsMatrix <- counts[, sel$Sample]
rownames(countsMatrix) <- vapply(strsplit(rownames(countsMatrix), "[.]"), `[`, "", 1)
countsMatrix <- countsMatrix[!duplicated(rownames(countsMatrix)), ]
storage.mode(countsMatrix) <- "integer"
labels <- as.character(sel$Class)
cat("counts matrix:", dim(countsMatrix), "\n")

# cqn is about ninety minutes on this machine, one quantile-regression fit per sample, so the
# expression matrix is cached: a later failure must not cost it again.
cacheE <- file.path(OUT, "gene_expr.rds")
if (file.exists(cacheE)) {
  geneExprMatrix <- readRDS(cacheE)
  cat("expression matrix from cache:", dim(geneExprMatrix), "\n")
} else {
  myAnnotation <- getGenesAnnotation(rownames(countsMatrix))
  geneExprMatrix <- calculateGeneExpressionValues(countsMatrix, annotation = myAnnotation)
  geneExprMatrix <- geneExprMatrix[!is.na(rownames(geneExprMatrix)), ]
  saveRDS(geneExprMatrix, cacheE)
  cat("expression matrix:", dim(geneExprMatrix), "\n")
}
stopifnot(identical(colnames(geneExprMatrix), sel$Sample))

cacheQ <- file.path(OUT, "qa_results.rds")
if (file.exists(cacheQ)) {
  QAResults <- readRDS(cacheQ)
} else {
  QAResults <- RNAseqQA(geneExprMatrix, toRemoval = TRUE, toPNG = FALSE, toPDF = FALSE,
                        outdir = file.path(OUT, "qa"))
  saveRDS(QAResults, cacheQ)
}
qualityMatrix <- QAResults$matrix
qualityLabels <- labels[-which(colnames(geneExprMatrix) %in% QAResults$outliers)]
cat("quality samples per class:\n"); print(table(qualityLabels))
cat("paper Table 1 quality samples: 295 CERVIX_TUMOR, 284 CORPUS_TUMOR, 21 HEALTHY\n")

cond <- as.factor(qualityLabels)
mod <- model.matrix(~cond); mod0 <- model.matrix(~1, data = data.frame(cond))
n.sv <- num.sv(qualityMatrix, mod, method = "leek")
cat("n.sv (leek):", n.sv, "\n")
svobj <- sva(qualityMatrix, mod, mod0, n.sv = n.sv)
nmod <- ncol(mod); mod1 <- cbind(mod, svobj$sv)
gammahat <- (qualityMatrix %*% mod1 %*% solve(t(mod1) %*% mod1))[, (nmod + 1):(nmod + svobj$n.sv)]
batchMatrix <- qualityMatrix - gammahat %*% t(svobj$sv)

wr <- function(M, name) {
  con <- file(file.path(OUT, name), "wb"); writeBin(as.vector(M), con, size = 4); close(con)
}
wr(qualityMatrix, "quality_matrix.f32")       # genes x samples, column-major
wr(batchMatrix, "batch_matrix.f32")
writeLines(rownames(qualityMatrix), file.path(OUT, "genes.txt"))
writeLines(colnames(qualityMatrix), file.path(OUT, "samples.txt"))
writeLines(qualityLabels, file.path(OUT, "labels.txt"))
writeLines(as.character(svobj$n.sv), file.path(OUT, "n_sv.txt"))
cat("done:", dim(qualityMatrix), "\n")
