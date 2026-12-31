#!/usr/bin/env Rscript
# N0453: boosted C5.0, the paper's classifier. Section 3: "boosted C5.0 ... 'C50' ... packages have been used
# accordingly. ... All packages with default setting were used." and "As for boosted C5.0, we use 10 trails
# for boosting."
#
# usage: c50_fit.R DIR TRIALS
#   DIR/xtr.bin xtr.dim ytr xte.bin xte.dim -> DIR/pred (0/1), DIR/prob (P(class 1))
suppressMessages(library(C50))
a <- commandArgs(TRUE); d <- a[1]; trials <- as.integer(a[2])
rd <- function(n) {
  dim <- as.integer(readLines(file.path(d, paste0(n, ".dim"))))
  as.data.frame(matrix(readBin(file.path(d, paste0(n, ".bin")), "double", prod(dim)), dim[1], dim[2]))
}
xtr <- rd("xtr"); xte <- rd("xte")
ytr <- factor(as.integer(readLines(file.path(d, "ytr"))), levels = c(0, 1))
if (nlevels(droplevels(ytr)) < 2) {            # a degenerate training set: predict the one class present
  lev <- as.integer(levels(droplevels(ytr))[1])
  writeLines(as.character(rep(lev, nrow(xte))), file.path(d, "pred"))
  writeLines(as.character(rep(lev, nrow(xte))), file.path(d, "prob"))
} else {
  m <- C5.0(xtr, ytr, trials = trials)
  p <- predict(m, xte, type = "class")
  pr <- predict(m, xte, type = "prob")[, "1"]
  writeLines(as.character(as.integer(as.character(p))), file.path(d, "pred"))
  writeLines(format(pr, digits = 10), file.path(d, "prob"))
}
