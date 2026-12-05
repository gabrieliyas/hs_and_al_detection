"""Check how the Ibrohim & Budi (2019) benchmark's hate speech labels are built.

Standalone script: save it in the repository root and run

    python definitional_gap_check.py
    python definitional_gap_check.py path/to/re_dataset.csv

It reads the RAW benchmark file (13,169 rows, before the Stage 1 cleaning),
because the target, category and level columns are not kept in ib_cleaned.csv.
Counts therefore differ slightly from the 12,733-row cleaned set.

It answers three questions:
1. How do the two main indicators (HS, Abusive) overlap?
2. Do the extra hate speech columns (target, category, level) exist only for
   HS = 1 posts?
3. How many HS = 1 posts have an attribute-based category (religion, race,
   physical, gender) and how many have only "other" (invective/slander)?
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

DEFAULT_PATH = "data/raw/re_dataset.csv"
TARGET_COLS = ["HS_Individual", "HS_Group"]
ATTRIBUTE_COLS = ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]
CATEGORY_COLS = ATTRIBUTE_COLS + ["HS_Other"]
LEVEL_COLS = ["HS_Weak", "HS_Moderate", "HS_Strong"]


def share(count: int, total: int) -> str:
    """Format a count with its percentage of a total."""
    return f"{count:,} ({100 * count / total:.1f}%)" if total else f"{count:,}"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
    # latin-1 matches the decoding used by the Stage 1 preprocessing script
    raw = pd.read_csv(path, encoding="latin-1")

    needed = ["HS", "Abusive"] + TARGET_COLS + CATEGORY_COLS + LEVEL_COLS
    missing = [col for col in needed if col not in raw.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nFound: {raw.columns.tolist()}")

    print(f"Rows read: {len(raw):,}\n")

    print("1. Overlap of the two main indicators (rows = HS, columns = Abusive)")
    print(pd.crosstab(raw["HS"], raw["Abusive"], margins=True), "\n")

    hs = raw[raw["HS"] == 1]
    non_hs = raw[raw["HS"] == 0]

    print("2. Extra hate speech columns by HS value")
    sub_cols = TARGET_COLS + CATEGORY_COLS + LEVEL_COLS
    print(f"   HS = 0 rows with any target/category/level = 1: "
          f"{int((non_hs[sub_cols].sum(axis=1) > 0).sum()):,} of {len(non_hs):,}")
    print(f"   HS = 1 rows with a target (individual or group): "
          f"{share(int((hs[TARGET_COLS].sum(axis=1) > 0).sum()), len(hs))}")
    print(f"   HS = 1 rows with a category: "
          f"{share(int((hs[CATEGORY_COLS].sum(axis=1) > 0).sum()), len(hs))}")
    print(f"   HS = 1 rows with a level: "
          f"{share(int((hs[LEVEL_COLS].sum(axis=1) > 0).sum()), len(hs))}\n")

    has_attribute = hs[ATTRIBUTE_COLS].sum(axis=1) > 0
    only_other = (~has_attribute) & (hs["HS_Other"] == 1)
    no_category = (~has_attribute) & (hs["HS_Other"] == 0)
    print("3. Category of HS = 1 rows")
    print(f"   With an attribute-based category (religion/race/physical/gender): "
          f"{share(int(has_attribute.sum()), len(hs))}")
    print(f"   Only 'other' (invective/slander): {share(int(only_other.sum()), len(hs))}")
    print(f"   No category recorded: {share(int(no_category.sum()), len(hs))}")

    # The paper defines 'other' as swearing/ridicule with crude words or other
    # slander. HS_Other = 1 together with Abusive = 0 would be a tension inside
    # the benchmark's own labels, so count it.
    print("\n4. Among HS = 1 rows with only 'other': overlap with Abusive")
    other_hs = hs[only_other]
    print(pd.crosstab(other_hs["HS_Other"], other_hs["Abusive"], margins=True))
    print(f"   'Other' only and Abusive = 0: "
          f"{share(int((other_hs['Abusive'] == 0).sum()), len(other_hs))}")


if __name__ == "__main__":
    main()
