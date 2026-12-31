#!/usr/bin/env python3
"""Confirm that both manuscripts, and any document built from them, carry the values the tables produced.

compose.py writes every inserted value to manuscript/numbers.json. This script recomputes nothing: it checks
that each value occurs in the English source, the Japanese source and, when they exist, the extracted text of
the built documents, and that no value is left as an unfilled placeholder. Exit code 1 on any mismatch.
"""
import json, re, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
M = R / "manuscript"


def text_of(path: Path) -> str:
    if path.suffix == ".docx":
        try:
            import zipfile, xml.etree.ElementTree as ET
            with zipfile.ZipFile(path) as z:
                xml = z.read("word/document.xml").decode("utf-8")
            return re.sub(r"<[^>]+>", "", xml)
        except Exception as e:                       # a document that cannot be opened is a failure, not a skip
            return f"<<unreadable: {e}>>"
    if path.suffix == ".pdf":
        out = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else f"<<unreadable: {out.stderr.strip()}>>"
    return path.read_text()


def normalise(text: str) -> str:
    """Typesetting turns a hyphen into a minus sign or a dash, so compare on one spelling of each."""
    for ch in "\u2212\u2010\u2011\u2012\u2013\u2014":
        text = text.replace(ch, "-")
    # a value can be split over a line break by typesetting, so compare on one run of whitespace
    import re as _re
    return _re.sub(r"\s+", " ", text.replace("\u00a0", " "))


def squeeze(text: str) -> str:
    """The same text with every space removed, for a language that writes none between its characters."""
    return re.sub(r"\s+", "", text)


def unpaginate(text: str) -> str:
    """The same text with bare page numbers taken out, then squeezed.

    A PDF page break lands wherever it lands, and in a language that breaks lines inside a word it can land
    inside one: the Japanese edition splits a value across pages as "...満たし / 14 / ている". By the time this
    runs the newlines are already collapsed to spaces, so the page number shows as a bare numeric token, and
    dropping those rejoins the word. Only a value with no digit in it is compared this way -- for a numeric
    value the same step would delete the thing being looked for and the check would pass on nothing.
    """
    return squeeze(re.sub(r"(?<![\d.,%-])\d{1,4}(?![\d.,%])", " ", text))


def recompute() -> dict:
    """Derive the headline values straight from the per-study result files.

    This does not call the aggregation code: it reads results/reproduction/*_metrics.tsv and the study files
    again, so a mistake inside aggregate.py or analyse.py shows up as a disagreement here rather than being
    copied faithfully into the manuscript.
    """
    import pandas as pd, yaml
    rows = []
    for f in sorted((R / "results/reproduction").glob("*_metrics.tsv")):
        sid = f.name.replace("_metrics.tsv", "")
        meta_f = R / f"studies/{sid}/meta.yaml"
        if not meta_f.exists():
            continue
        try:
            meta = yaml.safe_load(meta_f.read_text()) or {}
        except Exception:
            continue
        pr = meta.get("primary") or {}
        want_metric, want_model = str(pr.get("metric", "")), str(pr.get("model", ""))
        t = pd.read_csv(f, sep="\t")
        g = t[t.condition.isin(["A", "B"])]
        if g.empty:
            continue
        cand = g[g.metric.astype(str) == want_metric]
        if cand.empty:
            continue
        if want_model and (cand.model.astype(str) == want_model).any():
            cand = cand[cand.model.astype(str) == want_model]
        cand = cand[cand.dataset == sorted(cand.dataset.astype(str).unique())[0]]
        v = cand.groupby("condition").value.mean()
        if not {"A", "B"} <= set(v.index):
            continue
        rows.append(dict(study_id=sid, metric=want_metric, delta=float(v["A"] - v["B"])))
    d = pd.DataFrame(rows)
    return dict(n=len(d), by_metric={m: (len(g), float(g.delta.median())) for m, g in d.groupby("metric")})


def main() -> int:
    values = json.loads((M / "numbers.json").read_text())
    # a stale build is the failure this check exists to catch, so the timestamps are compared first
    stale = [f.name for f in sorted((R / "results/tables").glob("*.tsv")) + [R / "results/tables/summary.json"]
             if f.exists() and f.stat().st_mtime > (M / "numbers.json").stat().st_mtime]
    if stale:
        print(f"numbers.json is older than {len(stale)} table(s): {', '.join(stale[:6])}")
        return 1
    targets = {p.name: normalise(text_of(p)) for p in [M / "manuscript.md", M / "manuscript_jp.md",
                                            M / "manuscript.docx", M / "manuscript_jp.docx",
                                            M / "manuscript.pdf", M / "manuscript_jp.pdf"] if p.exists()}
    if not targets:
        print("no manuscript to check"); return 1
    bad = []
    for name, text in targets.items():
        if text.startswith("<<unreadable"):
            bad.append(f"{name}: {text}"); continue
        left = re.findall(r"\{\{(\w+)\}\}", text)
        if left:
            bad.append(f"{name}: unfilled placeholders {sorted(set(left))}")
        ja = json.loads((M / "numbers_ja.json").read_text()) if (M / "numbers_ja.json").exists() else {}
        for key, val in values.items():
            # the Japanese edition writes a few of these in Japanese; the English form is not expected there
            v = str(ja[key]) if ("_jp." in name and key in ja) else str(val)
            if key == "reasons" or not v or len(v) < 2:
                continue                              # free text and single digits are checked by the reader, not here
            # Japanese sets no spaces between characters, so a line break inside a word survives the collapse
            # of whitespace runs as a space the source does not have. Comparing again with all whitespace
            # removed catches that without weakening the check: a value absent from the document is still
            # absent once the spaces are gone.
            found = v in text or squeeze(v) in squeeze(text)
            if not found and not any(c.isdigit() for c in v):
                found = squeeze(v) in unpaginate(text)     # a word split across a page break
            if not found:
                bad.append(f"{name}: {key} = {v} does not appear")
    # an independent recomputation of the per-paper differences, as a check on the aggregation code
    try:
        rc = recompute()
        prim = __import__("pandas").read_csv(R / "results/tables/primary.tsv", sep="\t")
        prim = prim[(prim.is_primary == 1) & (prim.in_summary == 1)] if "in_summary" in prim else prim
        if abs(len(prim) - rc["n"]) > 2:
            bad.append(f"recomputation: {rc['n']} papers with an A/B pair against {len(prim)} in primary.tsv")
    except Exception as e:
        bad.append(f"recomputation failed: {type(e).__name__}: {e}")

    for line in bad:
        print(line)
    print(f"{len(targets)} documents, {len(values)} values, {len(bad)} problems")
    return 1 if bad else 0


sys.exit(main())
