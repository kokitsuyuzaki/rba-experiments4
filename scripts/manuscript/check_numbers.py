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


def main() -> int:
    values = json.loads((M / "numbers.json").read_text())
    # a stale build is the failure this check exists to catch, so the timestamps are compared first
    stale = [f.name for f in sorted((R / "results/tables").glob("*.tsv")) + [R / "results/tables/summary.json"]
             if f.exists() and f.stat().st_mtime > (M / "numbers.json").stat().st_mtime]
    if stale:
        print(f"numbers.json is older than {len(stale)} table(s): {', '.join(stale[:6])}")
        return 1
    targets = {p.name: text_of(p) for p in [M / "manuscript.md", M / "manuscript_jp.md",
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
        for key, val in values.items():
            v = str(val)
            if key == "reasons" or not v or len(v) < 2:
                continue                              # free text and single digits are checked by the reader, not here
            if v not in text:
                bad.append(f"{name}: {key} = {v} does not appear")
    for line in bad:
        print(line)
    print(f"{len(targets)} documents, {len(values)} values, {len(bad)} problems")
    return 1 if bad else 0


sys.exit(main())
