"""Every studies/<ID>/ folder has its own `pipeline.py`.

Each test module prepends its own study folder to sys.path and then does `from pipeline import ...`, so the
first one collected would otherwise own the name `pipeline` in sys.modules and every later study's test would
import the wrong file. Dropping the name before each test module is imported makes each `from pipeline import`
resolve against the study folder that module just prepended. Objects already imported keep working, because
the test module still holds a reference to the class it imported.
"""
import sys


def pytest_collectstart(collector):
    """Fires immediately before a collector imports its module."""
    sys.modules.pop("pipeline", None)
