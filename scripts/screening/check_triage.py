"""Verify triage rows: 28 columns, vocabulary, verbatim quotes, real byte counts.
usage: check_rows.py rows.tsv
"""
import csv, gzip, re, sys, unicodedata, xml.etree.ElementTree as ET
from pathlib import Path

COLS = ("study_id pmcid doi year journal field title decision reason_code leak_classes evidence_level "
        "evidence_quote evidence_section accession data_url download_ok download_bytes n_samples n_features "
        "target preprocessing_steps dimension_reduction downstream_model cv_scheme primary_metric "
        "published_value released_code_url notes").split()
REASONS = {"", "DATA_NONPUBLIC", "DATA_REQUEST", "DATA_LINK_DEAD", "LABEL_MISSING", "RAW_MISSING",
           "CODE_MISSING", "ENV_FAIL", "METHOD_UNDERSPECIFIED", "LEAK_UNCERTAIN", "LEAK_ABSENT",
           "NO_OOS_EXTENSION", "COMPUTE", "NO_CV_METRIC", "OTHER"}
DECISIONS = {"eligible", "excluded", "uncertain"}
DL = {"", "yes", "no", "not_attempted", "partial"}
EV = {"", "E1", "E2", "E3", "E4", "E5", "E6"}

def norm(s):
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("\u2010", "-"), ("\u2011", "-"), ("\u2012", "-"), ("\u2013", "-"), ("\u2014", "-"),
                 ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u00a0", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\[[^\]]{0,30}\]", " ", s)
    s = re.sub(r"\(\s*(Fig|Figure|Table|Supplementary|Supplemental)[^)]{0,40}\)", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()

cache = {}
def article(pmc):
    if pmc not in cache:
        p = Path(f"/data/rba4/raw/fulltext/{pmc}.xml.gz")
        cache[pmc] = norm("".join(ET.fromstring(gzip.open(p, "rb").read()).itertext())) if p.exists() else ""
    return cache[pmc]

bad = 0
rows = list(csv.reader(open(sys.argv[1]), delimiter="\t", quoting=csv.QUOTE_NONE))
if rows and rows[0][:1] == ["study_id"]:
    rows = rows[1:]                      # the header is not a row to check
for i, r in enumerate(rows, 1):
    rid = r[0] if r else f"line{i}"
    if len(r) != 28:
        print(f"{rid}: WRONG COLUMN COUNT {len(r)}"); bad += 1; continue
    d = dict(zip(COLS, r))
    if d["decision"] not in DECISIONS:
        print(f"{rid}: bad decision {d['decision']!r}"); bad += 1
    if d["reason_code"] not in REASONS:
        print(f"{rid}: bad reason_code {d['reason_code']!r}"); bad += 1
    if d["decision"] == "eligible" and d["reason_code"]:
        print(f"{rid}: eligible but carries reason_code {d['reason_code']!r}"); bad += 1
    if d["decision"] != "eligible" and not d["reason_code"]:
        print(f"{rid}: {d['decision']} with no reason_code"); bad += 1
    if d["evidence_level"] not in EV:
        print(f"{rid}: bad evidence_level {d['evidence_level']!r}"); bad += 1
    if d["download_ok"] not in DL:
        print(f"{rid}: bad download_ok {d['download_ok']!r}"); bad += 1
    for lc in filter(None, (x.strip() for x in re.split(r"[;+]", d["leak_classes"]))):
        if lc not in {"L1", "L2", "L3", "L4", "L5", "L6", "L7"}:
            print(f"{rid}: bad leak class {lc!r}"); bad += 1
    q = norm(d["evidence_quote"])
    if q:
        a = article(d["pmcid"])
        if not a:
            print(f"{rid}: NO FULLTEXT for {d['pmcid']}"); bad += 1
        elif not all(part.rstrip(".,;: ") in a for part in q.split(" ... ")):
            print(f"{rid}: QUOTE NOT VERBATIM: {q[:130]!r}"); bad += 1
    # quoted fragments inside notes, when long enough to be a claim
    for frag in re.findall(r'"([^"]{25,})"', d["notes"]):
        a = article(d["pmcid"])
        if a and all(norm(frag).rstrip(".,;: ") not in a
                     for frag in [frag] + frag.split(" ... ")):
            print(f"{rid}: NOTES QUOTE NOT VERBATIM: {norm(frag)[:130]!r}"); bad += 1
    if d["download_ok"] in ("yes", "partial"):
        dl = Path("/home/ubuntu/rba-experiments4/studies") / d["study_id"] / "downloads.tsv"
        if not dl.exists():
            print(f"{rid}: download_ok={d['download_ok']} but no {dl}"); bad += 1
        else:
            recs = [x for x in csv.DictReader(open(dl), delimiter="\t") if x["status"] == "ok"]
            tot = sum(int(x["bytes"]) for x in recs)
            per = {int(x["bytes"]) for x in recs}
            got = re.sub(r"[^0-9]", "", d["download_bytes"] or "")
            if not got:
                print(f"{rid}: download_ok={d['download_ok']} but download_bytes empty (ok-total {tot})"); bad += 1
            else:
                # downloads.tsv is appended to as a study fetches more, and not always in the order triage
                # fetched them, so a figure recorded at triage time is the total of some set of these files
                # rather than of a leading run of them. The check is therefore an exact subset sum, which a
                # fabricated number would not satisfy: it names which files account for it, so a reader can
                # confirm the figure from the recorded sizes alone.
                sizes = [(x["file"], int(x["bytes"])) for x in recs]
                reach = {0: []}
                for name, b in sizes:
                    for v, names in list(reach.items()):
                        if v + b not in reach:
                            reach[v + b] = names + [name]
                want = int(got)
                if want != tot and want not in per and want not in reach:
                    print(f"{rid}: download_bytes {got} is not the ok-total {tot}, any single file, "
                          f"nor the total of any set of this record's files"); bad += 1
                elif want in reach and want != tot and want not in per:
                    note = ", ".join(reach[want])
                    print(f"  {rid}: download_bytes {got} accounted for by {len(reach[want])} of "
                          f"{len(sizes)} files ({note})")
    if d["download_ok"] == "yes" and not d["accession"] and not d["data_url"]:
        print(f"{rid}: download_ok=yes with no accession or data_url"); bad += 1
print(f"-- {len(rows)} rows, {bad} problems")
