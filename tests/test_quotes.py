"""Every quotation of a paper in a study's meta.yaml must be that paper's own words.

The evidence that a paper leaks is, in most of these studies, a sentence the paper itself wrote. A quotation
that has been tidied, completed or paraphrased is therefore a claim with nothing behind it, and three such
quotations were found by hand in this audit before this check existed. The checker is
scripts/screening/check_quotes.py; this test runs it so that the suite fails rather than a reader noticing.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_study_quotation_is_verbatim():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/screening/check_quotes.py")],
                       capture_output=True, text=True, cwd=ROOT)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
    assert "0 problems" in tail, f"{tail}\n{r.stdout}{r.stderr}"
