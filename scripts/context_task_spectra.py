"""Compatibility entry point for licl.analysis.context_task_spectra."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    runpy.run_module("licl.analysis.context_task_spectra", run_name="__main__")
else:
    from licl.analysis.context_task_spectra import *
