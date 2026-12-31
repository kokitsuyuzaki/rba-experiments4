## N0419 (doi:10.1016/j.placenta.2008.09.015): export what RMA is fitted *on*, not its output.
##
## The step under audit is RMA itself: "Robust Multi-array Average (RMA) normalization in RMA-BRB-Array
## Tools [23] resulted in a coefficient of variation of 0.001" (Results > Microarray data), fitted across
## all twelve HG-U133 Plus 2.0 arrays at once.  Its two cross-array parts are the quantile normalisation and
## the median-polish summarisation; its background correction is computed from one array's own intensities
## and so is held fixed in every condition and done here, exactly, with affy's own code.
##
## Writes to /data/rba4/processed/N0419/:
##   pm.f32            background-corrected PM intensities, (n_probes x n_arrays) column-major float32
##   pm_index.tsv      probe -> probe set, in the row order of pm.f32
##   arrays.tsv        array order, GSM id, series-matrix title, class
##   affy_rma.tsv.gz   affy::rma() on all twelve arrays, for the fidelity check in run.py
##
## Run as
##   R_LIBS=/data/rba4/rlib_nothread /data/conda/envs/rba4-r/bin/Rscript studies/N0419/prepare.R
## The conda build of preprocessCore in rba4-r aborts with "return code from pthread_create() is 22" on
## this machine, which takes affy::rma()'s quantile normalisation and median polish with it.  The private
## library holds preprocessCore 1.72.0 rebuilt with --disable-threading, which is the upstream workaround;
## it is single-threaded and numerically identical, and the shared environment is left untouched.
suppressMessages({library(affy); library(affxparser)})

CEL <- "/data/rba4/tmp/N0419_cel"
OUT <- "/data/rba4/processed/N0419"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

gsm <- sprintf("GSM3202%02d", 82:93)
title <- c("Control 1", "Case 1", "Case 2", "Control 2", "Control 3", "Control 4",
           "Case 3", "Control 5", "Control 6", "Control 7", "Case 4", "Control 8")
cls <- ifelse(grepl("^Case", title), "PE", "C")
stopifnot(sum(cls == "PE") == 4, sum(cls == "C") == 8)

ab <- ReadAffy(filenames = file.path(CEL, paste0(gsm, ".CEL.gz")))
sampleNames(ab) <- gsm
cat("arrays:", ncol(exprs(ab)), " cdf:", ab@cdfName, "\n")

## the full published normalisation, for the fidelity check
e <- exprs(rma(ab))
write.table(data.frame(probeset = rownames(e), e, check.names = FALSE),
            gzfile(file.path(OUT, "affy_rma.tsv.gz")), sep = "\t", quote = FALSE, row.names = FALSE)
cat("affy::rma():", nrow(e), "probe sets\n")

## the input to the two cross-array steps: per-array background correction only
bg <- bg.correct(ab, method = "rma")
pm.list <- probeset.indices <- NULL
idx <- indexProbes(bg, "pm")                       # list: probe set -> cel indices of its PM probes
nm <- rep(names(idx), lengths(idx))
rows <- unlist(idx, use.names = FALSE)
M <- intensity(bg)[rows, , drop = FALSE]
storage.mode(M) <- "double"
cat("PM probes:", nrow(M), " probe sets:", length(idx), "\n")

con <- file(file.path(OUT, "pm.f32"), "wb")
writeBin(as.vector(as.numeric(M)), con, size = 4)   # column-major: array j is M[, j]
close(con)
write.table(data.frame(probe = seq_len(nrow(M)), probeset = nm),
            file.path(OUT, "pm_index.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(order = seq_along(gsm), gsm = gsm, title = title, class = cls),
            file.path(OUT, "arrays.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("done\n")
