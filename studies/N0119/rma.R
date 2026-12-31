# N0119: RMA on the 3,579,193 PM cells of the brainarray ENTREZG definition, fitted two ways.
#
#   stage bg        RMA convolution background correction of every array (a per-array step, no leak),
#                   and, in the same pass, the sum of the sorted intensities over the arrays of each
#                   fitting set, which gives the two quantile references
#   stage qn        every array mapped to each reference and log2 transformed, written once per reference
#   stage mp        median-polish summarisation per probe set, over the arrays of the fitting set only.
#                   For the set fitted on the training arrays, extend.py then recovers the probe
#                   affinities from those arrays and summarises every held-out array against them,
#                   which is the out-of-sample extension of RMA (the construction frozen RMA uses).
#
# usage: Rscript rma.R <stage> [chunk args]
suppressMessages(library(preprocessCore))
OUT <- "/data/rba4/processed/N0119"
NP <- 3579193L
S <- read.csv(file.path(OUT, "samples.csv"))
NA_ <- nrow(S)
TRAIN <- which(S$train == 1L)
stopifnot(NA_ == 735L, length(TRAIN) == 367L)
SETS <- list(all = seq_len(NA_), train = TRAIN)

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
stage <- args[1]
CH <- 15L

if (stage == "bg") {
  alloc(file.path(OUT, "pm_bg.f32"), NA_)
  tsum <- list(all = numeric(NP), train = numeric(NP))
  for (s in seq(1, NA_, by = CH)) {
    j <- s:min(s + CH - 1L, NA_)
    m <- read_arrays(file.path(OUT, "pm_array.f32"), j)
    m <- rma.background.correct(m, copy = FALSE)
    write_arrays(file.path(OUT, "pm_bg.f32"), j, m)
    for (k in seq_along(j)) {
      v <- sort(m[, k])
      tsum$all <- tsum$all + v
      if (j[k] %in% TRAIN) tsum$train <- tsum$train + v
    }
    cat(sprintf("bg %d/%d\n", max(j), NA_)); flush.console()
  }
  for (nm in names(SETS)) {
    con <- file(file.path(OUT, sprintf("target_%s.f32", nm)), "wb")
    writeBin(tsum[[nm]] / length(SETS[[nm]]), con, size = 4); close(con)
  }
  cat("targets written\n")
}

if (stage == "qn") {
  tg <- lapply(names(SETS), function(nm)
    readBin(file.path(OUT, sprintf("target_%s.f32", nm)), "numeric", n = NP, size = 4))
  names(tg) <- names(SETS)
  for (nm in names(SETS)) alloc(file.path(OUT, sprintf("pm_qn_%s.f32", nm)), NA_)
  for (s in seq(1, NA_, by = CH)) {
    j <- s:min(s + CH - 1L, NA_)
    m <- read_arrays(file.path(OUT, "pm_bg.f32"), j)
    for (nm in names(SETS)) {
      q <- normalize.quantiles.use.target(m, tg[[nm]], copy = TRUE)
      write_arrays(file.path(OUT, sprintf("pm_qn_%s.f32", nm)), j, log2(pmax(q, 1e-6)))
    }
    cat(sprintf("qn %d/%d\n", max(j), NA_)); flush.console()
  }
  cat("quantile normalisation done\n")
}

if (stage == "mp") {
  nm <- args[2]                                   # "all" or "train": the arrays the model is fitted on
  grp <- readBin(file.path(OUT, "group_r.bin"), "integer", n = NP, size = 4)   # 1-based, probe-sorted
  ng <- max(grp)
  start <- c(1L, 1L + which(diff(grp) != 0L))
  stop <- c(start[-1] - 1L, NP)
  fitj <- SETS[[nm]]
  res <- matrix(NA_real_, ng, length(fitj))
  pf <- file.path(OUT, sprintf("pm_qn_%s_probe.f32", nm))
  con <- file(pf, "rb"); on.exit(close(con))
  CHG <- 400L
  for (g0 in seq(1, ng, by = CHG)) {
    g1 <- min(g0 + CHG - 1L, ng)
    a <- start[g0]; b <- stop[g1]; n <- b - a + 1L
    seek(con, where = 4 * NA_ * (a - 1L), origin = "start")
    blk <- matrix(readBin(con, "numeric", n = n * NA_, size = 4), nrow = NA_)   # arrays x probes
    blk <- t(blk)                                                              # probes x arrays
    sub <- grp[a:b] - grp[a] + 1L
    res[g0:g1, ] <- subColSummarizeMedianpolish(blk[, fitj, drop = FALSE], sub)
    cat(sprintf("mp %s %d/%d\n", nm, g1, ng)); flush.console()
  }
  con2 <- file(file.path(OUT, sprintf("fit_%s.f32", nm)), "wb")
  writeBin(as.numeric(res), con2, size = 4); close(con2)   # column-major: genes x length(fitj)
  cat(sprintf("fit_%s.f32 written: %d genes x %d arrays\n", nm, ng, length(fitj)))
}
