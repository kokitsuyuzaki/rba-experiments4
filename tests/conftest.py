"""Every studies/<ID>/ folder has its own `pipeline.py`.

Each study's test module prepends its own study folder to sys.path and then does `from pipeline import ...`.
Without help, the first test module collected owns the name `pipeline` in sys.modules and every later study's
test imports the wrong file, which makes the whole suite fail to collect as soon as two studies have tests.

This drops the name before each test module is imported, so each `from pipeline import ...` resolves against
the study folder that module has just prepended; it remembers which module object each test file ended up
with, and puts that one back in sys.modules while that file's tests run, so a `from pipeline import ...`
inside a test body still sees its own study's module.
"""
import sys

_OWNED = {}          # test file -> the pipeline module it imported


def _key(path):
    return str(path)


def pytest_collectstart(collector):
    """Fires immediately before a collector imports its module."""
    if _key(getattr(collector, "path", "")).endswith(".py"):
        sys.modules.pop("pipeline", None)


def pytest_collectreport(report):
    """After a test file has been imported, remember the pipeline module it bound to."""
    nid = report.nodeid
    if nid.endswith(".py") and "pipeline" in sys.modules:
        _OWNED[nid] = sys.modules["pipeline"]


def pytest_runtest_setup(item):
    """Put that file's own pipeline module back before its tests run."""
    for nid, mod in _OWNED.items():
        if item.nodeid.startswith(nid + "::"):
            sys.modules["pipeline"] = mod
            return
