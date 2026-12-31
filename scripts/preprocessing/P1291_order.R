# Recover the probe-set order of the CHP files: MAS 5.0 recomputed from the CEL files, matched by value,
# with the modal name per position over all 19 arrays.
suppressMessages({library(affxparser); library(affy)})
st <- get(load("/data/rba4/raw/P1291/E-MEXP-3260.eSet.r")); ab <- st[[1]]
s <- sprintf("%02da", 1:19)
m5 <- suppressMessages(exprs(mas5(ab[, paste0(s, ".CEL")], normalize = FALSE)))
chp <- sapply(s, function(x) readChp(sprintf("/data/rba4/raw/P1291/%s.CHP", x))$QuantificationEntries$Signal)
cand <- sapply(seq_along(s), function(j) rownames(m5)[order(m5[, j])][rank(chp[, j], ties.method = "first")])
nm <- apply(cand, 1, function(v) names(sort(table(v), decreasing = TRUE))[1])
agree <- mean(cand == nm)
cat("modal-name agreement:", round(agree, 4), " unique:", length(unique(nm)), " complete:", setequal(nm, rownames(m5)), "\n")
cat("correlation per array:", round(sapply(seq_along(s), function(j) cor(chp[, j], m5[nm, j])), 4), "\n")
aff <- grepl("^AFFX", nm); cat("AFFX count:", sum(aff), " all at the start:", all(which(aff) <= sum(aff)), "\n")
rest <- nm[!aff]; cat("non-AFFX part in lexicographic order:", identical(rest, sort(rest, method = "radix")), "\n")
writeLines(nm, "/data/rba4/processed/P1291/chp_probeset_order.txt")
saveRDS(list(mas5 = m5, chp = chp, names = nm), "/data/rba4/processed/P1291/order_check.rds")

# The per-array rank matching is a bijection; array 01a is taken as the order and checked on the other 18.
d <- readRDS("/data/rba4/processed/P1291/order_check.rds")
o1 <- rownames(d$mas5)[order(d$mas5[, 1])][rank(d$chp[, 1], ties.method = "first")]
stopifnot(setequal(o1, rownames(d$mas5)))
q <- sapply(1:19, function(j) quantile(abs(log2(d$chp[, j] / d$mas5[o1, j])), 0.999, na.rm = TRUE))
cat("order from 01a, 99.9th percentile |log2 ratio| per array:", round(max(q), 4), "\n")
stopifnot(max(q) < 0.05)
writeLines(o1, "/data/rba4/processed/P1291/chp_probeset_order.txt")
