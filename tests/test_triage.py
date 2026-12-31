"""The triage tables must stay machine-checkable: real columns, real vocabulary, verbatim quotes, real bytes.

The evidence base of this audit is these tables, so a paraphrase presented as a quotation is a defect of the
same kind as a wrong number. scripts/screening/check_triage.py is the check; this test runs it over every
table so the condition cannot quietly regress.
"""
import subprocess
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[1]
TABLES = sorted((R / "literature").glob("triage_*.tsv"))


@pytest.mark.parametrize("table", TABLES, ids=[t.stem for t in TABLES])
def test_triage_table_is_clean(table):
    out = subprocess.run([sys.executable, "-I", str(R / "scripts/screening/check_triage.py"), str(table)],
                         capture_output=True, text=True)
    last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    assert out.returncode == 0, out.stderr[-2000:]
    assert last.endswith("0 problems"), f"{table.name}:\n{out.stdout[-4000:]}"
