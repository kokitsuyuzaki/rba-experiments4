#!/usr/bin/env Rscript
# N0070 step 1: read the CEL files of the eutopic training cohort, apply the *per-array* half of RMA
# (the convolution background correction, which uses nothing from any other array) and export the
# probe-level PM matrix.  The two cross-array halves of RMA -- quantile normalisation and the
# median-polish summarisation -- are deliberately NOT done here: they are the fitted step under audit
# and are performed inside studies/N0070/pipeline.py, once per condition and per fold.
#
# Also exports the probeset -> gene symbol map of both platforms, so the Python side can restrict the
# summarisation to the disulfidptosis gene universe.
#
# Cohort (paper Table 1, "eutopic endometrial tissue", training set):
#   GSE25628  GPL571  (HG-U133A 2.0)    8 EMs eutopic endometrium  +  6 normal controls
#   GSE51981  GPL570  (HG-U133 Plus 2)  77 endometriosis           + 34 non-endometriosis controls
#                                        with no uterine/pelvic pathology
#   = 85 EMs vs 40 controls = 125 arrays.
# The 8 ectopic GSE25628 arrays belong to the paper's other task and are left out of this matrix;
# the paper does not say whether its RMA call included them (recorded as an assumption in meta.yaml).

.libPaths(c("/data/rba4/Rlib", .libPaths()))   # holds the CDF/annotation packages and a
                                               # preprocessCore rebuilt with --disable-threading
suppressMessages({library(affy); library(AnnotationDbi)})

RAW <- "/data/rba4/raw/N0070"
OUT <- "/data/rba4/processed/N0070"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

read_series_meta <- function(gse) {
  f <- gzfile(file.path(RAW, paste0(gse, "_series_matrix.txt.gz")), "rt")
  on.exit(close(f))
  acc <- NULL; chars <- list(); src <- NULL
  repeat {
    line <- readLines(f, n = 1)
    if (length(line) == 0 || startsWith(line, "!series_matrix_table_begin")) break
    p <- strsplit(line, "\t", fixed = TRUE)[[1]]
    v <- gsub('^"|"$', "", p[-1])
    if (startsWith(line, "!Sample_geo_accession")) acc <- v
    if (startsWith(line, "!Sample_characteristics_ch1")) chars[[length(chars) + 1]] <- v
    if (startsWith(line, "!Sample_source_name_ch1")) src <- v
  }
  list(acc = acc, chars = chars, src = src)
}

# ---- GSE25628: eutopic cohort = "disease state: Normal (eutopic)" (patients) + "Normal (control)"
m1 <- read_series_meta("GSE25628")
ds <- m1$chars[[which(sapply(m1$chars, function(v) any(grepl("disease state:", v))))]]
keep1 <- ds %in% c("disease state: Normal (eutopic)", "disease state: Normal (control)")
acc1 <- m1$acc[keep1]
y1 <- ifelse(ds[keep1] == "disease state: Normal (eutopic)", "EMs", "control")
cat("GSE25628 eutopic cohort:", length(acc1), "| EMs", sum(y1 == "EMs"), "control", sum(y1 == "control"), "\n")

# ---- GSE51981: endometriosis vs non-endometriosis with no uterine/pelvic pathology
m2 <- read_series_meta("GSE51981")
dis <- m2$chars[[which(sapply(m2$chars, function(v) any(grepl("endometriosis/no endometriosis:", v))))]]
keep2 <- m2$src %in% c("Endometriosis_Moderate/Severe", "Endometriosis_Minimal/Mild",
                       "Endometriosis_Severity Not Available",
                       "Non-Endometriosis_No Uterine Pelvic Pathology")
acc2 <- m2$acc[keep2]
y2 <- ifelse(dis[keep2] == "endometriosis/no endometriosis: Endometriosis", "EMs", "control")
cat("GSE51981 eutopic cohort:", length(acc2), "| EMs", sum(y2 == "EMs"), "control", sum(y2 == "control"), "\n")

stopifnot(length(acc1) == 14, length(acc2) == 111,
          sum(y1 == "EMs") + sum(y2 == "EMs") == 85,
          sum(y1 == "control") + sum(y2 == "control") == 40)

cel_for <- function(gse, acc) {
  d <- file.path(RAW, "cel", gse)
  all <- list.files(d, pattern = "\\.CEL\\.gz$", ignore.case = TRUE)
  idx <- match(acc, sub("^(GSM[0-9]+).*$", "\\1", all))
  stopifnot(!any(is.na(idx)))
  file.path(d, all[idx])
}

export <- function(gse, acc, y, tag) {
  f <- cel_for(gse, acc)
  ab <- ReadAffy(filenames = f, sampleNames = acc)
  cat(gse, "AffyBatch", nrow(exprs(ab)), "cells x", ncol(exprs(ab)), "arrays; cdf", cdfName(ab), "\n")
  bg <- bg.correct(ab, method = "rma")              # per-array convolution model: no other array is used
  P <- pm(bg)                                       # probes x arrays, natural scale
  ps <- probeNames(bg)
  stopifnot(identical(colnames(P), acc))
  cat(gse, "PM", nrow(P), "probes in", length(unique(ps)), "probesets\n")
  # P is probes x arrays; as.vector() walks it column by column, i.e. array 1's probes, then array 2's,
  # which numpy reads back as a C-ordered (arrays x probes) float32 matrix.
  con <- file(file.path(OUT, paste0(tag, "_pm.f64")), "wb")
  writeBin(as.vector(as.numeric(P)), con, size = 8)   # float64: float32 rounding moves tie boundaries, and
                                                      # 97 per cent of adjacent sorted PM values are ties here
  close(con)
  writeLines(ps, file.path(OUT, paste0(tag, "_probeset.txt")))
  write.table(data.frame(sample = acc, label = y, dataset = gse, platform = tag),
              file.path(OUT, paste0(tag, "_samples.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)

  # affy's own rma() over the same arrays: the reference the Python all-sample path is checked against
  e <- exprs(rma(ab, verbose = FALSE))
  write.table(data.frame(probeset = rownames(e), e, check.names = FALSE),
              gzfile(file.path(OUT, paste0(tag, "_affy_rma.tsv.gz"))), sep = "\t", row.names = FALSE, quote = FALSE)

  c(n_arrays = ncol(P), n_probes = nrow(P), n_probesets = length(unique(ps)))
}

i1 <- export("GSE25628", acc1, y1, "hgu133a2")
i2 <- export("GSE51981", acc2, y2, "hgu133plus2")

# ---- probeset -> gene symbol, both platforms
suppressMessages({library(hgu133a2.db); library(hgu133plus2.db)})
for (nm in c("hgu133a2", "hgu133plus2")) {
  db <- get(paste0(nm, ".db"))
  k <- keys(db, keytype = "PROBEID")
  m <- AnnotationDbi::select(db, keys = k, columns = "SYMBOL", keytype = "PROBEID")
  m <- m[!is.na(m$SYMBOL), ]
  write.table(m, file.path(OUT, paste0(nm, "_symbol.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
  cat(nm, "annotation rows", nrow(m), "symbols", length(unique(m$SYMBOL)), "\n")
}

writeLines(jsonlite::toJSON(list(hgu133a2 = as.list(i1), hgu133plus2 = as.list(i2)), auto_unbox = TRUE),
           file.path(OUT, "prepare_R_report.json"))
cat("done\n")
