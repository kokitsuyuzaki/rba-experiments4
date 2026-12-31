"""Make the per-study test modules coexist in one pytest session.

Every studies/<ID>/ folder has its own `pipeline.py`, and each study's test module prepends its own study
folder to sys.path and then does `from pipeline import ...`. With more than one such module in a session two
things go wrong, and both are fixed here:

1. The first module collected owns the name `pipeline` in sys.modules, so every later study's test imports
   the wrong file and the session fails to collect. The name is therefore dropped before each test module is
   imported, and the module object each test file bound to is put back while that file's tests run, so a
   `from pipeline import ...` inside a test body also sees its own study's module.
2. sys.path ends up ordered by collection, so the study folder in front belongs to whichever module was
   collected last. A joblib/loky worker started by a test pickles a stage by its qualified name
   `pipeline.<Class>` and re-imports `pipeline` from that front folder, which is then the wrong study. The
   running test file's own study folder is therefore moved to the front of sys.path before each test.

Nothing here changes what any test asserts; it only makes each module see the study folder it asked for.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_OWNED = {}          # test file nodeid -> the pipeline module it imported


def pytest_collectstart(collector):
    """Fires immediately before a collector imports its module."""
    if str(getattr(collector, "path", "")).endswith(".py"):
        sys.modules.pop("pipeline", None)


def pytest_collectreport(report):
    """After a test file has been imported, remember the pipeline module it bound to."""
    if report.nodeid.endswith(".py") and "pipeline" in sys.modules:
        _OWNED[report.nodeid] = sys.modules["pipeline"]


def pytest_runtest_setup(item):
    """Put this file's own study folder first on sys.path and its own pipeline module back in sys.modules."""
    m = re.fullmatch(r"test_(.+)\.py", Path(str(item.path)).name)
    if m:
        d = ROOT / "studies" / m.group(1)
        if d.is_dir():
            s = str(d)
            while s in sys.path: sys.path.remove(s)
            sys.path.insert(0, s)
    for nid, mod in _OWNED.items():
        if item.nodeid.startswith(nid + "::"):
            sys.modules["pipeline"] = mod
            return
