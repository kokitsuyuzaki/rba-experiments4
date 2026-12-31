"""Join the full-text scan with the search records, separate papers that study leakage from papers that contain it,
and rank what is worth reading in full."""
import csv, re, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
S = pd.read_csv(ROOT / "literature/screening.tsv", sep="\t").fillna("")
R = pd.read_csv(ROOT / "literature/search_results.tsv", sep="\t", dtype=str).fillna("")
seed = pd.read_csv(ROOT / "literature/seed_metadata.tsv", sep="\t", dtype=str).fillna("")
D = S.merge(R, on="pmcid", how="left").fillna("")
META = re.compile(r"data leakage|leaky|selection bias|optimistic(?:ally)? bias|over-?optimis|double dipping|circular analys|"
                  r"nested cross-?validation|bias(?:ed)? (?:estimate|performance|accuracy)|information leak|"
                  r"improperly|incorrectly appl|pitfall|common mistake|methodological (?:flaw|error)|reproducib", re.I)
AUDIT = re.compile(r"we (?:applied|performed|used|selected|normali|standardi|imputed|trained)|were (?:selected|applied|normalised|normalized|standardised|standardized|imputed|performed)", re.I)
D["studies_leakage"] = (D.title.str.contains(META) | D.evidence_sentences.str.contains(META)).astype(int)
D["seed"] = D.pmcid.isin(set(seed.pmcid)).astype(int)
D["retrievable"] = (D.data_mentions != "").astype(int)
D["rank_score"] = D.score + 3 * D.retrievable - 8 * D.studies_leakage - 20 * D.seed
D = D.sort_values(["rank_score", "score"], ascending=False)
cols = ["pmcid", "doi", "year", "journal", "title", "steps", "score", "rank_score", "retrievable", "studies_leakage",
        "seed", "data_mentions", "sections", "evidence_sentences"]
D[cols].to_csv(ROOT / "literature/candidates.tsv", sep="\t", index=False)
pri = D[(D.score >= 3) & (D.studies_leakage == 0) & (D.seed == 0) & (D.retrievable == 1)]
pri[cols].to_csv(ROOT / "literature/candidates_priority.tsv", sep="\t", index=False)
D[D.studies_leakage == 1][["pmcid", "doi", "year", "journal", "title", "score"]].to_csv(ROOT / "literature/prior_work_candidates.tsv", sep="\t", index=False)
print(f"scanned {len(S)}; with evidence sentences {sum(S.score > 0)}; priority candidates {len(pri)}; "
      f"papers that study leakage {int(D.studies_leakage.sum())}")
print(pri.steps.value_counts().head(10).to_string())
