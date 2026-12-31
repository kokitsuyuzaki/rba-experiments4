# N0119: read the PM intensities of the brainarray ENTREZG definition out of each HTA-2.0 CEL file.
# usage: Rscript read_cel.R <worker> <n_workers> [rev]
# Files already written are skipped, so extra workers can be added later; `rev` makes a late worker walk
# the list from the end, so it does not sit behind the files the first workers are already reading.
suppressMessages(library(affxparser))
a <- as.integer(commandArgs(TRUE))
OUT <- "/data/rba4/processed/N0119"
TMP <- file.path("/data/rba4/tmp/N0119", sprintf("w%d", a[1])); dir.create(TMP, showWarnings=FALSE)
idx <- readBin(file.path(OUT, "pm_cell1.bin"), "integer", n=file.size(file.path(OUT,"pm_cell1.bin"))/4, size=4)
gz <- sort(list.files("/data/rba4/tmp/N0119", pattern="\\.CEL\\.gz$", full.names=TRUE))
mine <- gz[seq(a[1], length(gz), by=a[2])]
if (length(a) > 2 && !is.na(a[3])) mine <- rev(mine)
cat(sprintf("worker %d: %d of %d files, %d probes\n", a[1], length(mine), length(gz), length(idx)))
for (f in mine) {
  gsm <- sub("_.*", "", basename(f))
  out <- file.path(OUT, "pm", paste0(gsm, ".f32"))
  if (file.exists(out) && file.size(out) == 4*length(idx)) next
  cel <- file.path(TMP, sub("\\.gz$", "", basename(f)))
  system2("gunzip", c("-c", shQuote(f)), stdout=cel)
  v <- readCelIntensities(cel)
  stopifnot(length(v) == 6892960)
  con <- file(paste0(out, ".part"), "wb"); writeBin(as.numeric(v[idx]), con, size=4); close(con)
  file.rename(paste0(out, ".part"), out)
  unlink(cel)
  cat(".", if (runif(1) < 0.02) sprintf(" [%s]\n", gsm) else "")
}
cat(sprintf("\nworker %d done\n", a[1]))
