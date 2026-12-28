"""Estimate the between-seed SD of macro-F1 from saved cross-validation runs.

Reads <root>/<C*>/fold_*/seed_*/predictions.csv (columns y_true, y_pred).
No model is run and no saved file is modified.

Run from the repository root:
    python analysis/seed_variance/run_seed_sd.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

DEFAULT_ROOT = "results/runs/left_truncation_v2/stage_14/e3_indobertweet"
DEFAULT_OUT = "results/analysis/seed_variance/e3_indobertweet"


def load_runs(condition_dir: Path) -> dict[int, dict[str, pd.DataFrame]]:
    """Return {seed: {fold name: predictions}} for one context condition."""
    runs: dict[int, dict[str, pd.DataFrame]] = {}
    for path in sorted(condition_dir.glob("fold_*/seed_*/predictions.csv")):
        seed = int(path.parent.name.split("_")[1])
        df = pd.read_csv(path)
        if not {"y_true", "y_pred"}.issubset(df.columns):
            raise SystemExit(f"{path}: need y_true and y_pred, "
                             f"found {df.columns.tolist()}")
        runs.setdefault(seed, {})[path.parent.parent.name] = df
    return runs


def macro_f1(df: pd.DataFrame, labels: list) -> float:
    return float(f1_score(df["y_true"], df["y_pred"], labels=labels,
                          average="macro", zero_division=0))


def condition_stats(name: str, runs: dict, expected_rows: int) -> tuple:
    """Per-seed pooled scores and seed SDs, in percentage points."""
    seeds = sorted(runs)
    if len(seeds) < 2:
        raise SystemExit(f"{name}: at least two seeds are required")
    folds = sorted(runs[seeds[0]])
    if any(sorted(runs[s]) != folds for s in seeds):
        raise SystemExit(f"{name}: seeds do not cover the same folds")

    pooled = {s: pd.concat([runs[s][f] for f in folds], ignore_index=True)
              for s in seeds}
    for s, df in pooled.items():
        if len(df) != expected_rows:
            raise SystemExit(f"{name} seed {s}: {len(df)} pooled rows, "
                             f"expected {expected_rows}")
    labels = sorted(set(pooled[seeds[0]]["y_true"]))
    if len(labels) != 3:
        raise SystemExit(f"{name}: expected 3 classes, found {labels}")

    for f in folds:  # every seed must be evaluated on the same held-out labels
        first = runs[seeds[0]][f]["y_true"].to_numpy()
        for s in seeds[1:]:
            if not np.array_equal(first, runs[s][f]["y_true"].to_numpy()):
                raise SystemExit(f"{name} {f}: y_true differs between seeds")

    scores = {s: 100 * macro_f1(pooled[s], labels) for s in seeds}
    fold_f1 = np.array([[100 * macro_f1(runs[s][f], labels) for f in folds]
                        for s in seeds])
    stats = {
        "condition": name,
        "n_seeds": len(seeds),
        "n_folds": len(folds),
        "mean_macro_f1": float(np.mean(list(scores.values()))),
        "pooled_sd": float(np.std(list(scores.values()), ddof=1)),
        "fold_level_sd": float(np.sqrt(np.mean(
            fold_f1.std(axis=0, ddof=1) ** 2))),
    }
    per_seed = [{"condition": name, "seed": s, "macro_f1": v}
                for s, v in scores.items()]
    return stats, per_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--expected-rows", type=int, default=900)
    args = parser.parse_args()

    conditions = sorted(p for p in args.root.glob("C*") if p.is_dir())
    if not conditions:
        raise SystemExit(f"No C* folders under {args.root}")

    table, per_seed = [], []
    for directory in conditions:
        stats, rows = condition_stats(
            directory.name, load_runs(directory), args.expected_rows)
        table.append(stats)
        per_seed += rows

    table, per_seed = pd.DataFrame(table), pd.DataFrame(per_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "seed_sd.csv", index=False)
    per_seed.to_csv(args.out / "per_seed_macro_f1.csv", index=False)

    print(per_seed.round(3).to_string(index=False))
    print()
    print(table.round(3).to_string(index=False))
    # Root mean square across conditions (assumes similar seed noise).
    for column in ["pooled_sd", "fold_level_sd"]:
        value = np.sqrt(np.mean(table[column] ** 2))
        print(f"SD_seed ({column}, percentage points): {value:.3f}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
