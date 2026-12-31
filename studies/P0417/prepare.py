"""P0417: unpack the released raw results of the comparison study into one tidy table.

Additional file 2 of the paper (the Electronic Appendix) ships, for every data set x method x cross-validation
repetition x fold, the held-out survival times, the censoring indicators and the predicted risk scores. The
pre-processed TCGA matrices themselves are NOT in the appendix ("due to their sizes the pre-processed data sets ...
cannot be provided in the Electronic Appendix ... available from the corresponding author upon request",
README.txt), so the models cannot be refitted; the released predictions are what makes condition A0 possible at
fidelity F1. See meta.yaml.

Output: /data/rba4/processed/P0417/predictions.tsv.gz with one row per held-out patient x setting.
"""
import subprocess, sys
from pathlib import Path
import pandas as pd

ESM = Path("/data/rba4/raw/P0417/esm/Additional_file_2_HornungWright")
OUT = Path("/data/rba4/processed/P0417"); OUT.mkdir(parents=True, exist_ok=True)
assert ESM.exists(), "unzip additional_file_2.zip into /data/rba4/raw/P0417/esm first"

R = r'''
esm <- "%s"; out <- "%s"

# analysis: (name of the setting in the paper, grid files, result folders)
cfg <- list(
  multiomics = list(grids=c("scenariogrid1","scenariogrid2","scenariogrid3",
                            "scenariogrid2_1","scenariogrid2_2","scenariogrid2_3"),
                    dirs =c("Results1","Results2","Results3","Results21","Results22","Results23")),
  twoblocks  = list(grids=c("scenariogridtwoblocks","scenariogridtwoblocks2"),
                    dirs =c("ResultsTwoBlocks","ResultsTwoBlocks2")),
  twoblocks_mutation = list(grids=c("scenariogridtwoblocksmutation"),
                    dirs =c("ResultsTwoBlocksMutation"))
)

rows <- list(); k <- 1
for (an in names(cfg)) {
  for (j in seq_along(cfg[[an]]$grids)) {
    load(file.path(esm, "Results", paste0(cfg[[an]]$grids[j], ".Rda")))   # -> scenariogrid
    sg <- scenariogrid
    dir <- file.path(esm, "Results", cfg[[an]]$dirs[j])
    files <- list.files(dir)
    idx <- sort(as.numeric(gsub(".Rda", "", gsub("res", "", files))))
    for (i in idx) {
      load(file.path(dir, paste0("res", i, ".Rda")))                      # -> res
      # The file name is the row of scenariogrid: this is how Evaluation_AnalysisCluster.R matches the two
      # ("indres2 <- sort(...); scenariogrid2 <- scenariogrid2[indres2,]" followed by loading res<indres2[k]>.Rda).
      # The 'settingind' element stored inside the files is NOT the grid row -- in folders with missing
      # iterations it equals the rank of the file among those present -- and using it mixes up the settings.
      si <- i
      for (b in seq_along(res$riskpreds)) {
        yt <- res$ytrue[[b]]; ys <- res$ytruestatus[[b]]; rp <- res$riskpreds[[b]]
        if (is.null(rp) || length(rp) == 0) next
        rows[[k]] <- data.frame(analysis=an, grid=cfg[[an]]$grids[j], setting=si,
                                dataset=sub(".Rda", "", sg$dat[si]), method=sg$method[si],
                                cvind=sg$cvind[si], fold=sg$cvfoldind[si],
                                time=as.numeric(yt), status=as.numeric(ys), risk=as.numeric(rp),
                                stringsAsFactors=FALSE)
        k <- k + 1
      }
    }
  }
}
d <- do.call(rbind, rows)
d$method[d$method == "randomsurvivalforest"] <- "RSF"
gz <- gzfile(file.path(out, "predictions.tsv.gz"), "w")
write.table(d, gz, sep="\t", row.names=FALSE, quote=FALSE)
close(gz)
cat(nrow(d), "rows\n")
''' % (ESM, OUT)

if not (OUT / "predictions.tsv.gz").exists():
    p = Path("/data/rba4/tmp/P0417_unpack.R"); p.write_text(R)
    subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", str(p)], check=True)

d = pd.read_csv(OUT / "predictions.tsv.gz", sep="\t")
print(d.shape)
print(d.groupby("analysis").agg(datasets=("dataset", "nunique"), methods=("method", "nunique"),
                                settings=("setting", "nunique"), patients=("risk", "size")))
print(sorted(d.method.unique()))
print(sorted(d.dataset.unique()))
