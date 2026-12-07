"""LICL numerical research components. Imports do not start jobs."""

# Support imports in previously exported notebooks.
from importlib import import_module
import sys

for _old, _new in {
    "models": "model",
    "data": "training.data",
    "optimization": "training.optimization",
    "evaluation": "analysis.evaluation",
    "theory": "analysis.theory",
}.items():
    globals()[_old] = import_module(f".{_new}", __name__)
    sys.modules[f"{__name__}.{_old}"] = globals()[_old]
