# N0123 - MeDeCom worker.
#
# Reads a directory of jobs written by studies/N0123/pipeline.py and, for each, runs the authors' own
# factoriser on the fitting samples and projects the held-out samples onto the fitted LMC profiles.
#
#   in/<job>.bin    float64, column-major, (n_cpg x n_fit) then (n_cpg x n_held)
#   in/<job>.dim    n_cpg n_fit n_held kappa lambda ninit itermax seed
#   out/<job>.A     float64, column-major, (kappa x n_fit) then (kappa x n_held)
#
# factorize.alternate is MeDeCom's own core routine and is called with exactly the arguments runMeDeCom
# passes for its full-data fit (opt.method "MeDeCom.cppTAfact", t.method "cppTAfact", init "random",
# opt = NINIT, eps = num.tol).  runMeDeCom's outer wrapper is bypassed only because it exists to choose
# kappa and lambda by cross-validation, and the paper fixes both (kappa = 8, lambda = 0.001); NFOLDS = 0
# is not a usable way to ask runMeDeCom for that, it indexes out of bounds.
#
# factorize.regr is MeDeCom's own fixed-T solver: for each held-out column it minimises ||d - T a||^2 over
# the probability simplex with RQuadSimplex.  That is the out-of-sample extension, in the package's own code.

.libPaths(c("/data/rba4/src/N0123/Rlib", .libPaths()))
suppressMessages(library(MeDeCom))

args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
jobs <- args[-1]

for (job in jobs) {
  fdim <- file.path(root, "in", paste0(job, ".dim"))
  fbin <- file.path(root, "in", paste0(job, ".bin"))
  fout <- file.path(root, "out", paste0(job, ".A"))
  if (file.exists(fout)) next

  d <- scan(fdim, quiet = TRUE)
  n_cpg <- d[1]; n_fit <- d[2]; n_held <- d[3]
  kappa <- d[4]; lambda <- d[5]; ninit <- d[6]; itermax <- d[7]; seed <- d[8]

  con <- file(fbin, "rb")
  v <- readBin(con, "double", n = n_cpg * (n_fit + n_held))
  close(con)
  Dfit  <- matrix(v[seq_len(n_cpg * n_fit)], nrow = n_cpg, ncol = n_fit)
  Dheld <- if (n_held > 0) {
    matrix(v[(n_cpg * n_fit + 1):length(v)], nrow = n_cpg, ncol = n_held)
  } else NULL

  set.seed(seed)
  fr <- MeDeCom:::factorize.alternate(
    Dfit,
    k        = kappa,
    method   = "MeDeCom.cppTAfact",
    t.method = MeDeCom:::T_METHODS[["MeDeCom.cppTAfact"]],
    lambda   = lambda,
    init     = "random",
    opt      = ninit,
    itermax  = itermax,
    ncores   = 1,
    eps      = 1e-8
  )
  Afit <- fr$A
  Aheld <- if (!is.null(Dheld)) MeDeCom::factorize.regr(Dheld, fr$T)$A else matrix(numeric(0), nrow = kappa, ncol = 0)

  dir.create(file.path(root, "out"), showWarnings = FALSE, recursive = TRUE)
  con <- file(paste0(fout, ".tmp"), "wb")
  writeBin(as.vector(Afit), con)
  if (n_held > 0) writeBin(as.vector(Aheld), con)
  close(con)
  file.rename(paste0(fout, ".tmp"), fout)
  cat("done", job, "\n")
}
