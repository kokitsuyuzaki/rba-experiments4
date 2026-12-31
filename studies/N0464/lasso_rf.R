#!/usr/bin/env Rscript
# N0464: the paper's own feature-selection cascade, called once per (condition, seed, fold).
#
#   cv.glmnet(x, y, family = "binomial", nfolds = 5)   lambda.1se -> candidate genes with non-zero coefficients
#   randomForest(x[, candidates], y)                   MeanDecreaseGini -> the top n_hub of them
#
# Methods 2.6: "The optimal regularization parameter was determined by 5-fold cross-validation, and the
# lambda.1se criterion was selected to obtain a more parsimonious feature set" and "The top eight genes ranked
# by MeanDecreaseGini were retained for further evaluation."
#
# usage: lasso_rf.R DIR SEED N_HUB
#   DIR/x.bin x.dim y   -> DIR/candidates (1-based column numbers), DIR/hub (1-based column numbers)
suppressMessages({library(glmnet); library(randomForest)})
a <- commandArgs(TRUE); d <- a[1]; seed <- as.integer(a[2]); n_hub <- as.integer(a[3])
dim <- as.integer(readLines(file.path(d, "x.dim")))
x <- matrix(readBin(file.path(d, "x.bin"), "double", prod(dim)), dim[1], dim[2])
y <- factor(as.integer(readLines(file.path(d, "y"))))
set.seed(seed)
cv <- cv.glmnet(x, y, family = "binomial", nfolds = 5)
b <- as.matrix(coef(cv, s = "lambda.1se"))[-1, 1]
cand <- which(b != 0)
if (length(cand) == 0) {                       # lambda.1se can shrink everything away in a small fold
  b2 <- as.matrix(coef(cv, s = "lambda.min"))[-1, 1]
  cand <- which(b2 != 0)
}
if (length(cand) == 0) cand <- order(-abs(apply(x[y == levels(y)[1], , drop = FALSE], 2, mean) -
                                          apply(x[y == levels(y)[2], , drop = FALSE], 2, mean)))[1:n_hub]
if (length(cand) <= n_hub) {
  hub <- cand
} else {
  set.seed(seed)
  rf <- randomForest(x[, cand, drop = FALSE], y, importance = TRUE)
  gini <- rf$importance[, "MeanDecreaseGini"]
  hub <- cand[order(-gini)][1:n_hub]
}
writeLines(as.character(cand), file.path(d, "candidates"))
writeLines(as.character(hub), file.path(d, "hub"))
