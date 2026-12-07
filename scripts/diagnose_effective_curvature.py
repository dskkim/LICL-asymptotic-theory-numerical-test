"""Compatibility entry point for licl.analysis.diagnose_effective_curvature."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    runpy.run_module("licl.analysis.diagnose_effective_curvature", run_name="__main__")
else:
    from licl.analysis.diagnose_effective_curvature import *
