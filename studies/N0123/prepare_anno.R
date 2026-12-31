# N0123 - probe -> chromosome and annotated-SNP table for the Illumina EPIC array.
#
# The paper filters "annotated single nucleotide polymorphisms, sites on the sex chromosomes and potentially
# cross-reactive sites".  Neither the SNP rule nor the cross-reactive list is named, so this table records the
# two quantities a defensible filter needs and prepare.py applies the conservative one (a SNP at the
# interrogated CpG or at the single-base extension).  See meta.yaml reproduction.assumptions.
#
# Run once, in the isolated annotation environment created for this study (the shared rba4-r environment is
# deliberately not touched, because minfi would have to be added to it while other studies are using it):
#
#   /data/conda/miniforge3/bin/mamba create -y -p /data/rba4/src/N0123/annoenv -c conda-forge -c bioconda \
#        bioconductor-illuminahumanmethylationepicanno.ilm10b4.hg19
#   /data/rba4/src/N0123/annoenv/bin/Rscript studies/N0123/prepare_anno.R

suppressMessages(library(IlluminaHumanMethylationEPICanno.ilm10b4.hg19))

a <- getAnnotation(IlluminaHumanMethylationEPICanno.ilm10b4.hg19)
out <- data.frame(
  probe       = rownames(a),
  chr         = a$chr,
  snp_cpg_sbe = !is.na(a$CpG_rs) | !is.na(a$SBE_rs),
  snp_any     = !is.na(a$Probe_rs) | !is.na(a$CpG_rs) | !is.na(a$SBE_rs)
)
dir.create("/data/rba4/processed/N0123", showWarnings = FALSE, recursive = TRUE)
write.table(out, "/data/rba4/processed/N0123/epic_anno.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
cat(sprintf("probes %d  chrX %d  chrY %d  snp_cpg_sbe %d  snp_any %d\n",
            nrow(out), sum(out$chr == "chrX"), sum(out$chr == "chrY"),
            sum(out$snp_cpg_sbe), sum(out$snp_any)))
