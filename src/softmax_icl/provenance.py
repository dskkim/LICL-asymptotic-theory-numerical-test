"""Portable provenance; no absolute machine paths are required in configs."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import json
import platform
import shutil
import subprocess


def environment_record(root):
    versions = {}
    for name in ("numpy", "jax", "jaxlib", "flax", "optax"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    git = shutil.which("git")
    record = {"python": platform.python_version(), "platform": platform.platform(), "versions": versions,
              "git_commit": None, "git_dirty": None}
    if git:
        def read(*args):
            r = subprocess.run([git, "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8")
            return r.stdout.strip() if r.returncode == 0 else None
        record["git_commit"] = read("rev-parse", "HEAD")
        status = read("status", "--porcelain")
        record["git_dirty"] = status != "" if status is not None else None
    root = Path(root)
    manifest = root / "docs/upstream_manifest.json"
    if manifest.exists():
        record["upstream"] = json.loads(manifest.read_text(encoding="utf-8"))
    # Uncommitted work remains reproducible through a content manifest.
    sources = [*root.glob("src/**/*.py"), *root.glob("scripts/*.py"), root / "pyproject.toml"]
    record["source_sha256"] = {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in sorted(sources) if f.is_file()}
    return record


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
