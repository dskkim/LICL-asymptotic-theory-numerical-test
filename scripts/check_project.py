"""Read-only integrity/environment check; does not import JAX or run a model."""
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "docs/upstream_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = ROOT / item["destination"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError(f"Upstream file changed: {path}")
    original = json.loads((ROOT / "docs/source_manifest.json").read_text(encoding="utf-8"))
    for name, digest in original["original_project_files"].items():
        path = ROOT / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Original file changed: {path}")
    print(json.dumps({"project_root": str(ROOT), "upstream_integrity": "pass",
        "dependencies": {name: importlib.util.find_spec(name) is not None
                         for name in ("numpy", "jax", "flax", "optax")}}, indent=2))


if __name__ == "__main__":
    main()
