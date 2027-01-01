"""Read-only check of the recorded SHA-256 hashes of a pipeline run.

For every run manifest and artifact index, each recorded hash is compared with
the file now on disk. Nothing is written or modified.

Usage (from the project root):
    python analysis/data_checks/check_hash_integrity.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

RUN_ROOT = Path("results/runs/left_truncation_v2")
SOURCE_KEYS = {
    "utility_sha256": "experiment_utils.py",
    "protocol_sha256": "experiment_protocol.md",
    "pipeline_sha256": "pipeline.md",
}


def classify(path: Path, expected: str) -> str:
    """Return ok, line-endings, changed or missing for one recorded hash."""
    if not path.is_file():
        return "missing"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return "ok"
    lf = data.replace(b"\r\n", b"\n")
    for variant in (lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(variant).hexdigest() == expected:
            return "line-endings"
    return "changed"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_records(root: Path):
    """Yield (recording file, target file, expected hash) triples."""
    run_root = root / RUN_ROOT
    for manifest_path in sorted(run_root.rglob("_run_manifest.json")):
        if "pre_migration" in manifest_path.parts:
            continue
        manifest = read_json(manifest_path)
        recorded = dict(manifest.get("input_sha256", {}))
        recorded.update(manifest.get("metadata", {}).get("output_sha256", {}))
        recorded[manifest["script_name"]] = manifest["script_sha256"]
        for key, name in SOURCE_KEYS.items():
            recorded[name] = manifest[key]
        for name, expected in recorded.items():
            # Manifests written on Windows store backslash separators.
            yield manifest_path, root / name.replace("\\", "/"), expected

    for index_path in sorted(run_root.rglob("artifacts_sha256.json")):
        for name, expected in read_json(index_path).get("sha256", {}).items():
            target = index_path.parent / name.replace("\\", "/")
            # Some index keys describe files kept in a model directory.
            if target.is_file():
                yield index_path, target, expected

    marker_path = run_root / "stage_15" / "stage15_complete.json"
    if marker_path.is_file():
        expected = read_json(marker_path).get("canonical_strategy_decision_sha256")
        if expected:
            target = root / "results/training_strategy_decision.json"
            yield marker_path, target, expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    root = parser.parse_args().root.resolve()

    totals: Counter[str] = Counter()
    problems: dict[tuple[str, str], list[str]] = defaultdict(list)
    for source, target, expected in collect_records(root):
        status = classify(target, expected)
        # Stages 3-8 recorded the configurations before Stage 8 amended them.
        earlier = root / "results/config/pre_stage_8" / target.name
        if (status != "ok" and target.parent == root / "results/config"
                and classify(earlier, expected) == "ok"):
            status = "pre-stage-8"
        totals[status] += 1
        if status not in ("ok", "pre-stage-8"):
            shown = (target.relative_to(root) if target.is_relative_to(root)
                     else target)
            problems[(status, shown.as_posix())].append(
                source.relative_to(root / RUN_ROOT).as_posix())

    if not totals:
        print(f"No recorded hashes found under {root / RUN_ROOT}.")
        return 2
    print("Records checked:", dict(totals))
    for (status, target), sources in sorted(problems.items()):
        print(f"[{status}] {target}  ({len(sources)} record(s), "
              f"first: {sources[0]})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
