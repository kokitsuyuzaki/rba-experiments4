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
# usage: Rscript rma.R bg <worker> <n_workers>
# The arrays are cut into chunks of 15 and the chunks dealt round robin, so several workers can run at
# once: each writes only its own arrays' slots of pm_bg.f32 and keeps its own list of finished arrays, so
# an interrupted run resumes where it stopped.
suppressMessages(library(affy))
OUT <- "/data/rba4/processed/N0119"
NP <- 3579193L
S <- read.csv(file.path(OUT, "samples.csv"))
NA_ <- nrow(S)
stopifnot(NA_ == 735L, sum(S$train == 1L) == 367L)

read_arrays <- function(path, j) {          # j: array indices (1-based) -> NP x length(j) matrix
  con <- file(path, "rb")
  on.exit(close(con))
  m <- matrix(0, NP, length(j))
  for (k in seq_along(j)) {
    seek(con, where = 4 * NP * (j[k] - 1), origin = "start")
    m[, k] <- readBin(con, "numeric", n = NP, size = 4)
  }
  m
}

write_arrays <- function(path, j, m) {
  con <- file(path, "r+b")
  on.exit(close(con))
  for (k in seq_along(j)) {
    seek(con, where = 4 * NP * (j[k] - 1), origin = "start")
    writeBin(as.numeric(m[, k]), con, size = 4)
  }
}

alloc <- function(path, n) {
  if (!file.exists(path) || file.size(path) != 4 * NP * n) {
    con <- file(path, "wb"); z <- numeric(NP)
    for (i in seq_len(n)) writeBin(z, con, size = 4)
    close(con)
  }
}

args <- commandArgs(TRUE)
stopifnot(args[1] == "bg")
W <- as.integer(args[2]); NW <- as.integer(args[3])
CH <- 15L
DONE <- file.path(OUT, sprintf("bg_done_%d.txt", W))
done <- if (file.exists(DONE)) as.integer(readLines(DONE)) else integer(0)
alloc(file.path(OUT, "pm_bg.f32"), NA_)
starts <- seq(1, NA_, by = CH)
for (s in starts[seq(W, length(starts), by = NW)]) {
  j <- s:min(s + CH - 1L, NA_)
  if (all(j %in% done)) next
  m <- read_arrays(file.path(OUT, "pm_array.f32"), j)
  for (k in seq_along(j)) m[, k] <- bg.adjust(m[, k])
  write_arrays(file.path(OUT, "pm_bg.f32"), j, m)
  done <- c(done, j); writeLines(as.character(done), DONE)
  cat(sprintf("bg %d/%d\n", max(j), NA_)); flush.console()
}
cat(sprintf("worker %d: background correction done\n", W))
