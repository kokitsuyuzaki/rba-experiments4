# N0119: the RMA convolution background correction of every array, on the 3,579,193 PM cells of the
# brainarray ENTREZG definition. This is a per-array step: it carries no leak and is identical in every
# condition. Everything after it (the quantile reference, the median-polish summarisation and the
# out-of-sample extension) is in rma.py.
#
# affy::bg.adjust rather than preprocessCore::rma.background.correct: every C routine of the installed
# preprocessCore 1.72.0 aborts with "return code from pthread_create() is 22" in this environment,
# whatever R_THREADS is set to, which is the known broken-threading build of that package. affy 1.88.0
# carries its own single-threaded implementation of the same convolution model and runs.
#
# One file in and one file out per array, written through a .part rename. An earlier version of this
# script kept all the arrays in one file and seeked to each array's offset: interleaving seek() and
# writeBin() on an R connection opened "r+b" silently dropped the first write after every seek, which
# left the first array of every chunk filled with zeros. Nothing here seeks, so nothing can be lost, and
# an interrupted run resumes on the arrays whose output file is missing.
#
# usage: Rscript rma.R bg <worker> <n_workers>
suppressMessages(library(affy))
OUT <- "/data/rba4/processed/N0119"
NP <- 3579193L
S <- read.csv(file.path(OUT, "samples.csv"))
stopifnot(nrow(S) == 735L, sum(S$train == 1L) == 367L)
dir.create(file.path(OUT, "bg"), showWarnings = FALSE)

args <- commandArgs(TRUE)
stopifnot(args[1] == "bg")
W <- as.integer(args[2]); NW <- as.integer(args[3])
mine <- seq(W, nrow(S), by = NW)
cat(sprintf("worker %d: %d of %d arrays\n", W, length(mine), nrow(S))); flush.console()
for (n in seq_along(mine)) {
  i <- mine[n]
  gsm <- S$gsm[i]
  out <- file.path(OUT, "bg", paste0(gsm, ".f32"))
  if (file.exists(out) && file.size(out) == 4 * NP) next
  v <- readBin(file.path(OUT, "pm", paste0(gsm, ".f32")), "numeric", n = NP, size = 4)
  stopifnot(length(v) == NP, max(v) > 0)
  v <- bg.adjust(v)
  con <- file(paste0(out, ".part"), "wb"); writeBin(v, con, size = 4); close(con)
  file.rename(paste0(out, ".part"), out)
  if (n %% 10 == 1) { cat(sprintf("  bg worker %d: %d/%d\n", W, n, length(mine))); flush.console() }
}
cat(sprintf("worker %d: background correction done\n", W))
