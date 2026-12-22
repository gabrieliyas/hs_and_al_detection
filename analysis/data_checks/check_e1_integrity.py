"""Read-only integrity check of the Experiment I (Stage 3-5) result files.

Confirms that the Stage 5 outputs, the run files Stage 5 consumed, and the
source files it was produced with are byte-identical to what was recorded.
It deliberately ignores the shared configs that Stage 8 amended afterwards,
because the Stage 5 manifest does not list them as inputs.

Run from the repository root (standard library only):
    python check_e1_integrity.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
EVAL_DIR = ROOT / "results/runs/left_truncation_v2/experiment_i/evaluation"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compare(label: str, path: Path, expected: str | None) -> bool:
    """Print a line only for a problem; return True when the file matches."""
    if not path.is_file():
        print(f"MISSING  [{label}] {path}")
        return False
    if sha256_file(path) != expected:
        print(f"CHANGED  [{label}] {path}")
        return False
    return True


def main() -> int:
    manifest = read_json(EVAL_DIR / "_run_manifest.json")
    index = read_json(EVAL_DIR / "artifacts_sha256.json")

    results = []
    for name, digest in index["sha256"].items():
        results.append(compare("output", EVAL_DIR / name, digest))
    for name, digest in manifest["input_sha256"].items():
        results.append(compare("input", ROOT / name, digest))

    sources = {
        "script_sha256": manifest["script_name"],
        "utility_sha256": "experiment_utils.py",
        "protocol_sha256": "experiment_protocol.md",
        "pipeline_sha256": "pipeline.md",
    }
    for key, name in sources.items():
        results.append(compare("source", ROOT / name, manifest.get(key)))

    failed = results.count(False)
    print(f"Checked {len(results)} files; problems: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
