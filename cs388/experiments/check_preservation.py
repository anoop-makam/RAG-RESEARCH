"""Read-only comparison against the pre-Step-1 CS391 file snapshot.

Run from the repository root: python -B -m cs388.experiments.check_preservation
This does not execute any CS391 experiment, deserialize a model, or write files.
"""

from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "cs388/data/cs391_preservation_manifest.json"
EXCLUDED = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}


def snapshot():
    files = {}
    for base, directories, filenames in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in EXCLUDED
                          and not (Path(base) == ROOT and name == "cs388")]
        for filename in filenames:
            path = Path(base) / filename
            if path.is_symlink():
                continue
            relative = path.relative_to(ROOT).as_posix()
            if relative == ".env":
                stat = path.stat()
                files[relative] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            else:
                digest = sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                files[relative] = digest.hexdigest()
    return files


def check_preservation():
    before = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    after = snapshot()
    changed = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
    removed = sorted(before.keys() - after.keys())
    added = sorted(after.keys() - before.keys())
    return {"passed": not (changed or removed or added), "baseline_entries": len(before),
            "current_entries": len(after), "changed": changed, "removed": removed, "added": added,
            "note": "Regular file content hashes; .env metadata only; Git, environments, caches, and symlinks excluded."}


def main():
    result = check_preservation()
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
