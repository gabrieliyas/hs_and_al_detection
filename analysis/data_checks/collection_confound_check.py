"""Check how class relates to collection method in the contextual dataset.

Descriptive only: no data is modified. Run from the repository root:
    python analysis/data_checks/collection_confound_check.py
    python analysis/data_checks/collection_confound_check.py --csv <file.csv>

The report is printed and saved to
results/analysis/collection_confound/report.txt.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd

DEFAULT_CSV = "data/raw/contextual_dataset.csv"
OUT_DIR = Path("results/analysis/collection_confound")
REQUIRED = ["post_id", "target_text", "label", "context_needed",
            "collection_method"]
PARENT_COUNT_NAMES = ["context_size_available", "parent_count_available"]


def cramers_v(table: pd.DataFrame) -> float:
    """Cramér's V of a contingency table (0 = none, 1 = complete)."""
    obs = table.to_numpy(dtype=float)
    n = obs.sum()
    expected = obs.sum(1, keepdims=True) @ obs.sum(0, keepdims=True) / n
    chi2 = ((obs - expected) ** 2 / expected).sum()
    k = min(obs.shape) - 1
    return math.sqrt(chi2 / (n * k)) if k > 0 else float("nan")


def cross(df: pd.DataFrame, row: str, col: str) -> list[str]:
    """Counts and column percentages (e.g. per class)."""
    counts = pd.crosstab(df[row], df[col], margins=True, margins_name="Total")
    share = pd.crosstab(df[row], df[col], normalize="columns") * 100
    return [f"--- {row} x {col} (counts)", counts.to_string(),
            f"--- percentage within {col}", share.round(1).to_string()]


def keyword_hit(row: pd.Series) -> bool:
    """Does any of the keywords occur in the target text?"""
    words = [w.strip(" \"'").lower()
             for w in re.split(r"[;,|]", str(row["keyword_used"]))]
    text = str(row["target_text"]).lower()
    return any(w and w in text for w in words)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}\n"
                         f"Available: {df.columns.tolist()}")
    df["collection_method"] = df["collection_method"].fillna("(empty)")

    out = [f"File: {args.csv}", f"Rows: {len(df)}",
           f"Duplicate post_id: {df['post_id'].duplicated().sum()}", ""]

    # 1. Main association: collection method x class
    out += cross(df, "collection_method", "label")
    table = pd.crosstab(df["collection_method"], df["label"])
    out += [f"Cramér's V: {cramers_v(table):.3f}", ""]

    # 2. Complete-context subset (used for C0-C4)
    parent_col = next((c for c in PARENT_COUNT_NAMES if c in df.columns), None)
    if parent_col:
        matched = df[df[parent_col] == 4]
        out += [f"=== Complete context ({parent_col} = 4): {len(matched)} rows"]
        out += cross(matched, "collection_method", "label")
        v = cramers_v(pd.crosstab(matched["collection_method"],
                                  matched["label"]))
        out += [f"Cramér's V: {v:.3f}", ""]
        # 3. Final quota cells
        cells = pd.crosstab([df[parent_col], df["context_needed"]],
                            df["label"], margins=True, margins_name="Total")
        out += ["=== Quota cells: parent count x context_needed x class",
                cells.to_string(), ""]
    else:
        out += ["(skipped) parent-count column not found", ""]

    # 4. Keywords in the target text (risk of lexical cues)
    if "keyword_used" in df.columns:
        has_kw = df["keyword_used"].fillna("").astype(str).str.strip().ne("")
        out += ["=== Posts with keyword_used, per class",
                has_kw.groupby(df["label"]).sum().to_string()]
        sub = df[has_kw].copy()
        if len(sub):
            sub["hit"] = sub.apply(keyword_hit, axis=1)
            stats = sub.groupby("label")["hit"].agg(["sum", "count", "mean"])
            stats["mean"] = (stats["mean"] * 100).round(1)
            stats.columns = ["contains_keyword", "n", "percent"]
            out += ["--- target text contains its keyword (substring)",
                    stats.to_string()]
        out += [""]

    # 5. Post dates per class
    if "post_date" in df.columns:
        dates = pd.to_datetime(df["post_date"], errors="coerce",
                               format="mixed")
        month = dates.dt.to_period("M").astype(str)
        out += [f"Unreadable dates: {dates.isna().sum()}",
                "=== Post month x class",
                pd.crosstab(month, df["label"]).to_string()]

    report = "\n".join(out)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.txt").write_text(report, encoding="utf-8")
    try:
        print(report)
    except UnicodeEncodeError:  # older Windows consoles
        print(report.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
