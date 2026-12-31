"""N0223 — the two external gene lists the paper uses, and the stand-ins this audit had to put in their place.

The paper's candidate pool needs three external lists:

  1. the 1,584 eRNAs "predicted according to the PreSTIGE algorithm as previously descirbed [21, 22]"
  2. the ImmPort immune-related genes
  3. the InnateDB immune-related genes

None of the three could be obtained here:

  * the PreSTIGE list traces back through ref 22 (Cai et al. 2021, PMC8226176) and its own ref
    (Gu et al. 2019, PMC6468641) to Vucicevic et al. 2015, PMC4614992, whose Supplementary Materials zip
    `kccy-14-02-977641-s001.zip` holds the 2,695 long ncRNAs overlapping PreSTIGE-predicted tissue-specific
    enhancers. PMC's file server answers automated requests for that zip with a reCAPTCHA page, the Europe
    PMC supplementaryFiles endpoint returns HTTP 500 for every identifier tried, and the article is not in
    the PMC Open Access subset, so the file is not on the FTP mirror either. Bypassing the bot check is
    outside what this audit may do.
  * ImmPort's gene lists are behind a registration wall; this audit may not create accounts or log in.
  * every InnateDB download path tried returned 404.

So the pool chain below is a **declared surrogate**, fixed before any condition was run, and the whole of
condition A/B is reported at fidelity F3 because of it. What a surrogate universe costs is comparability
with the published 125-eRNA pool and the published 9-gene signature; what it does not touch is the A-vs-B
contrast, because both arms are given the identical universe and the identical immune set, and the only
thing that differs between them is which samples the fitted steps saw.

  surrogate eRNA universe : GENCODE v36 genes with gene_type == "lncRNA" (the release Xena's STAR counts are
      annotated against). The paper's "eRNAs" are annotated gene symbols of lncRNA type -- seven of its nine
      published signature genes (FAAHP1 is a pseudogene, TMEM184A and IQANK1 are protein-coding; the other
      six are lncRNA) -- so the biotype is the closest fixed, external, non-data-driven rule available.
      It is far larger than the paper's 1,565, which makes the selection step more consequential, not less.
  surrogate immune set : human genes annotated to GO:0002376 "immune system process" or any of its
      descendants in go-basic.obo, taken from goa_human.gaf. A fixed external definition of the same kind
      ImmPort and InnateDB provide.

Writes /data/rba4/processed/N0223/surrogate.json and the two boolean masks as .npy.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0223")
OUT = Path("/data/rba4/processed/N0223")

IMMUNE_ROOT = "GO:0002376"      # immune system process


def gene_types() -> dict:
    """gene_id (versioned, as Xena uses) -> gene_type, from the GENCODE v36 GTF."""
    out = {}
    with gzip.open(RAW / "gencode.v36.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[2] != "gene":
                continue
            attr = f[8]
            gid = attr.split('gene_id "', 1)[1].split('"', 1)[0]
            gtype = attr.split('gene_type "', 1)[1].split('"', 1)[0]
            out[gid] = gtype
    return out


def immune_descendants() -> set:
    """GO:0002376 and every term reachable from it by is_a / part_of, from go-basic.obo."""
    parents = {}
    term = None
    for line in (RAW / "go-basic.obo").read_text().splitlines():
        line = line.strip()
        if line == "[Term]":
            term = None
        elif line.startswith("id: GO:"):
            term = line[4:]
        elif term and line.startswith("is_a: GO:"):
            parents.setdefault(term, set()).add(line[6:16])
        elif term and line.startswith("relationship: part_of GO:"):
            parents.setdefault(term, set()).add(line[22:32])
    children = {}
    for c, ps in parents.items():
        for p in ps:
            children.setdefault(p, set()).add(c)
    seen, stack = {IMMUNE_ROOT}, [IMMUNE_ROOT]
    while stack:
        for c in children.get(stack.pop(), ()):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def immune_symbols(terms: set) -> set:
    """Gene symbols annotated to any of `terms` in goa_human.gaf, NOT qualifier excluded."""
    syms = set()
    with gzip.open(RAW / "goa_human.gaf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 10:
                continue
            if "NOT" in f[3]:
                continue
            if f[4] in terms:
                syms.add(f[2])
    return syms


def main() -> None:
    g = pd.read_csv(OUT / "genes.tsv", sep="\t")
    gt = gene_types()
    types = np.asarray([gt.get(e, "") for e in g.ensembl])

    universe = types == "lncRNA"

    terms = immune_descendants()
    syms = immune_symbols(terms)
    immune = np.isin(g.symbol.values, list(syms))

    np.save(OUT / "universe_mask.npy", universe)
    np.save(OUT / "immune_mask.npy", immune)

    sig = ["FAAHP1", "TP73-AS1", "WDFY3-AS2", "LINC01184", "AL365259.1",
           "TMEM184A", "AC007255.1", "IQANK1", "AC084375.1"]
    sig_info = {}
    for s in sig:
        i = np.flatnonzero(g.symbol.values == s)
        sig_info[s] = {"gene_type": types[i[0]] if len(i) else None,
                       "in_surrogate_universe": bool(universe[i[0]]) if len(i) else None}

    info = {
        "surrogate_universe_rule": 'GENCODE v36 gene_type == "lncRNA"',
        "n_surrogate_universe": int(universe.sum()),
        "paper_universe": "1584 PreSTIGE eRNAs, 1565 of them retrieved from TCGA-THCA (not obtainable, see module docstring)",
        "surrogate_immune_rule": f"GO {IMMUNE_ROOT} (immune system process) and descendants, goa_human.gaf",
        "n_immune_go_terms": len(terms),
        "n_immune_symbols_in_go": len(syms),
        "n_surrogate_immune_in_matrix": int(immune.sum()),
        "paper_immune": "ImmPort + InnateDB immune-related genes (not obtainable, see module docstring)",
        "published_signature_biotypes": sig_info,
        "n_published_signature_in_surrogate_universe": int(sum(
            bool(v["in_surrogate_universe"]) for v in sig_info.values())),
        "gene_type_counts_top": dict(pd.Series(types).value_counts().head(12)),
    }
    (OUT / "surrogate.json").write_text(json.dumps(info, indent=1, default=int))
    print(json.dumps(info, indent=1, default=int))


if __name__ == "__main__":
    main()
