### cv.glmnet exactly as the released code calls it (TARGET_ALL_P2_bmp_lasso_functions.R: LASSOFeature):
### family="binomial", type.measure="class", nfolds=5, alpha from the command line, s=lambda.min.
### Reads two raw float64 matrices written by run.py and writes the predicted classes and probabilities.
suppressMessages(library(glmnet))
a <- commandArgs(TRUE)
dir <- a[1]; alpha <- as.numeric(a[2]); seed <- as.integer(a[3]); nfolds <- as.integer(a[4])
rd <- function(n) {
  d <- as.integer(readLines(file.path(dir, paste0(n, ".dim"))))
  matrix(readBin(file.path(dir, paste0(n, ".bin")), "double", n = d[1] * d[2]), nrow = d[1], ncol = d[2])
}
Xtr <- rd("xtr"); Xte <- rd("xte")
ytr <- as.integer(readLines(file.path(dir, "ytr")))
set.seed(seed)
fit <- cv.glmnet(x = Xtr, y = ytr, family = "binomial", type.measure = "class", nfolds = nfolds, alpha = alpha)
cls <- predict(fit, Xte, s = fit$lambda.min, type = "class")
prob <- predict(fit, Xte, s = fit$lambda.min, type = "response")
co <- as.vector(coef(fit, s = fit$lambda.min))
writeLines(as.character(as.integer(cls)), file.path(dir, "pred"))
writeLines(format(as.vector(prob), digits = 10), file.path(dir, "prob"))
writeLines(as.character(which(co[-1] != 0) - 1L), file.path(dir, "selected"))
writeLines(format(fit$lambda.min, digits = 10), file.path(dir, "lambda"))
