## N0431 (doi:10.1530/erc-10-0235): export what RMA is fitted *on*, not its output.
##
## The step under audit is the normalisation: "Expression data for each set of patients under consideration
## were normalised in GeneSpringGX independently using the RMA algorithm as well as to the median expression
## value of each gene across all samples" (Materials and methods > Gene expression analysis).  RMA's two
## cross-array parts are the quantile normalisation and the median-polish summarisation; its background
## correction uses one array's own intensities only, so it is held fixed in every condition and done here,
## exactly, with affy's own code.
##
## Writes to /data/rba4/processed/N0431/:
##   pm.f32            background-corrected PM intensities, (n_probes x 37) column-major float32
##   pm_index.tsv      probe -> probe set, in the row order of pm.f32
##   arrays.tsv        array order, GSM id, series-matrix title, tissue, cycle, BRCA status
##   affy_rma.tsv.gz   affy::rma() on all 37 arrays, for the fidelity check in run.py
##
## Run as
##   R_LIBS=/data/rba4/rlib_nothread /data/conda/envs/rba4-r/bin/Rscript studies/N0431/prepare.R
## (see studies/N0419/prepare.R for why the private preprocessCore is needed).
suppressMessages({library(affy); library(affxparser)})

CEL <- "/data/rba4/tmp/N0431_cel"
OUT <- "/data/rba4/processed/N0431"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

meta <- read.delim(na.strings = "", text = "gsm\ttissue\tcycle
GSM277776\tFTEn\tLuteal
GSM277777\tFTEn\tLuteal
GSM277778\tFTEn\tLuteal
GSM277779\tFTEn\tLuteal
GSM277780\tFTEn\tLuteal
GSM277781\tFTEn\tLuteal
GSM277782\tFTEn\tFollicular
GSM277783\tFTEn\tFollicular
GSM277784\tFTEn\tFollicular
GSM277785\tFTEn\tFollicular
GSM277786\tFTEn\tFollicular
GSM277787\tFTEn\tFollicular
GSM277788\tFTEb\tLuteal
GSM277789\tFTEb\tLuteal
GSM277790\tFTEb\tLuteal
GSM277791\tFTEb\tLuteal
GSM277792\tFTEb\tLuteal
GSM277793\tFTEb\tLuteal
GSM277794\tFTEb\tFollicular
GSM277795\tFTEb\tFollicular
GSM277796\tFTEb\tFollicular
GSM277797\tFTEb\tFollicular
GSM277798\tFTEb\tFollicular
GSM277799\tFTEb\tFollicular
GSM277800\tHGSC\tNA
GSM277801\tHGSC\tNA
GSM277802\tHGSC\tNA
GSM277803\tHGSC\tNA
GSM277804\tHGSC\tNA
GSM277805\tHGSC\tNA
GSM277806\tHGSC\tNA
GSM277807\tHGSC\tNA
GSM277808\tHGSC\tNA
GSM277809\tHGSC\tNA
GSM277810\tHGSC\tNA
GSM277811\tHGSC\tNA
GSM277812\tHGSC\tNA", stringsAsFactors = FALSE)
stopifnot(nrow(meta) == 37, sum(meta$tissue == "HGSC") == 13,
          sum(meta$tissue != "HGSC") == 24, sum(meta$cycle == "Luteal", na.rm = TRUE) == 12)

ab <- ReadAffy(filenames = file.path(CEL, paste0(meta$gsm, ".CEL.gz")))
sampleNames(ab) <- meta$gsm
cat("arrays:", ncol(exprs(ab)), " cdf:", ab@cdfName, "\n")

e <- exprs(rma(ab))
write.table(data.frame(probeset = rownames(e), e, check.names = FALSE),
            gzfile(file.path(OUT, "affy_rma.tsv.gz")), sep = "\t", quote = FALSE, row.names = FALSE)
cat("affy::rma():", nrow(e), "probe sets\n")

bg <- bg.correct(ab, method = "rma")
idx <- indexProbes(bg, "pm")
nm <- rep(names(idx), lengths(idx))
M <- intensity(bg)[unlist(idx, use.names = FALSE), , drop = FALSE]
cat("PM probes:", nrow(M), " probe sets:", length(idx), "\n")

con <- file(file.path(OUT, "pm.f32"), "wb")
writeBin(as.vector(as.numeric(M)), con, size = 4)
close(con)
write.table(data.frame(probe = seq_len(nrow(M)), probeset = nm),
            file.path(OUT, "pm_index.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(cbind(order = seq_len(nrow(meta)), meta), file.path(OUT, "arrays.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("done\n")
