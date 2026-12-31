"""Compare the probes selected here with the accessions listed in the paper's Supplementary Table S1.

The CHP files hold MAS 5.0 Signal without probe-set names, so a name vector has to be attached by hand.
Two orders are tried: the chip-definition order the CHP entries actually follow (recovered in
scripts/preprocessing/P1291_order.py) and the alphabetical order of the same names.
"""
import gzip, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
rows, hdr = [], None
with gzip.open("/data/rba4/raw/P1291/GPL96.annot.gz", "rt", errors="replace") as f:
    on = False
    for l in f:
        if l.startswith("!platform_table_begin"): on = True; hdr = next(f).rstrip("\n").split("\t"); continue
        if l.startswith("!platform_table_end"): break
        if on: rows.append(l.rstrip("\n").split("\t"))
i_id, i_acc = hdr.index("ID"), hdr.index("GenBank Accession")
p2a = {r[i_id]: r[i_acc] for r in rows if len(r) > i_acc}
order = [l.strip() for l in open("/data/rba4/processed/P1291/chp_probeset_order.txt")]
pos = {p: i for i, p in enumerate(order)}; lex = sorted(order)
sel = json.load(open(ROOT / "studies/P1291/results.json"))["selected_probes_all_samples"]
idx = sorted(pos[p] for p in sel)
pub = {l.strip() for l in open(ROOT / "studies/P1291/published_table_s1_accessions.txt") if l.strip()}
out = {}
for name, names in (("chip_definition_order", order), ("alphabetical_order", lex)):
    a = {p2a.get(names[i], "") for i in idx} - {""}
    out[name] = dict(n_with_accession=len(a), reproduced=len(a & pub), extra=sorted(a - pub)[:20])
out["published_entries"] = len(pub)
out["unmatched_under_alphabetical"] = sorted(pub - {p2a.get(lex[i], "") for i in idx})
(ROOT / "studies/P1291/compare_published.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
