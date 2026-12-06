"""Pull candidate example posts for Chapter II (Sections 2.1.5 to 2.1.7).

Standalone script. Save it in the repository root and run, for example:

    python sample_examples.py data/processed/ctx_cleaned.csv
    python sample_examples.py path/to/contextual.csv --n 5 --seed 7

The input is the contextual dataset (one row per post) with these columns:
post_id, target_text, parent_1 .. parent_4, label, HS, AL, context_needed,
context_type. Both label spellings are accepted (neither / abusive_language /
hate_speech, or N / AL / HS).

What it does
------------
1. Splits the posts into example groups (see GROUPS): explicit and implicit hate
   speech, explicit and implicit abusive language, and neither.
2. Keeps only posts whose text length fits a table cell.
3. Draws a few candidates per group (and per context_type for the implicit
   groups) with a fixed seed, so the draw is reproducible.
4. Masks @mentions, URLs, e-mail addresses and phone numbers. Words are NOT
   censored. Real names in the text are not detected: read each candidate and
   check it by hand.
5. Writes examples/candidates.csv and examples/candidates.md.

The script only selects candidates. You still choose the final examples by
reading them, and you cite each one by post_id.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "neither": "N", "abusive_language": "AL", "hate_speech": "HS",
    "N": "N", "AL": "AL", "HS": "HS",
}
REQUIRED = ["post_id", "target_text", "label", "HS", "AL", "context_needed"]
PARENT_COLS = ["parent_4", "parent_3", "parent_2", "parent_1"]

# (group name, HS, AL, context_needed, split by context_type?)
GROUPS = [
    ("HS eksplisit tanpa AL", 1, 0, 0, False),
    ("HS eksplisit dengan AL", 1, 1, 0, False),
    ("HS implisit (butuh konteks)", 1, None, 1, True),
    ("AL eksplisit", 0, 1, 0, False),
    ("AL butuh konteks", 0, 1, 1, True),
    ("Netral", 0, 0, 0, False),
]

MENTION = re.compile(r"@\w+")
URL = re.compile(r"https?://\S+|www\.\S+")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+?62|0)[\d\s-]{8,14}\d(?!\d)")


def mask(text: object) -> str:
    """Mask user names, links, e-mail addresses and phone numbers."""
    if not isinstance(text, str):
        return ""
    text = EMAIL.sub("[surel]", text)
    text = URL.sub("[tautan]", text)
    text = PHONE.sub("[nomor]", text)
    text = MENTION.sub("@pengguna", text)
    return re.sub(r"\s+", " ", text).strip()


def load(path: Path) -> pd.DataFrame:
    """Read the file and check the columns and indicator values."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nFound: {df.columns.tolist()}")
    df["label"] = df["label"].map(LABEL_MAP)
    if df["label"].isna().any():
        raise SystemExit("Unrecognized label values; expected N/AL/HS or the long spellings.")
    for col in ["HS", "AL", "context_needed"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    if "context_type" not in df.columns:
        df["context_type"] = ""
    return df


def pick(
    pool: pd.DataFrame, n: int, seed: int, min_chars: int, max_chars: int,
) -> pd.DataFrame:
    """Length filter, then a seeded random draw of up to n posts."""
    length = pool["target_text"].fillna("").str.len()
    pool = pool[(length >= min_chars) & (length <= max_chars)]
    pool = pool.drop_duplicates(subset="target_text")
    return pool.sample(n=min(n, len(pool)), random_state=seed)


def build_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Collect candidates for every example group."""
    parts = []
    for name, hs, al, ctx, by_type in GROUPS:
        pool = df[(df["HS"] == hs) & (df["context_needed"] == ctx)]
        if al is not None:
            pool = pool[pool["AL"] == al]
        if args.unanimous_only and args.status_col:
            pool = pool[pool[args.status_col].astype(str).str.lower() == "bulat"]
        if by_type:
            # one draw per context_type, so each reason for needing context appears
            for ctype, sub in pool.groupby("context_type", dropna=False):
                chosen = pick(sub, args.n_per_type, args.seed, args.min_chars, args.max_chars)
                chosen = chosen.assign(group=f"{name} / {ctype}")
                parts.append(chosen)
        else:
            chosen = pick(pool, args.n, args.seed, args.min_chars, args.max_chars)
            parts.append(chosen.assign(group=name))
        print(f"{name}: {len(pool)} posts in pool")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def write_outputs(cands: pd.DataFrame, out_dir: Path, n_parents: int) -> None:
    """Write the CSV and a readable Markdown file with masked text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["group", "post_id", "label", "HS", "AL", "context_needed", "context_type",
            "target_group", "target_group_attribute",
            # check these before quoting a post as a genuine example
            "collection_method", "keyword_used", "post_date"]
    keep = [c for c in keep if c in cands.columns]
    table = cands[keep].copy()
    table["target_text"] = cands["target_text"].map(mask)
    for col in PARENT_COLS:
        if col in cands.columns:
            table[col] = cands[col].map(mask)
    table.to_csv(out_dir / "candidates.csv", index=False)

    lines = ["# Kandidat contoh (teks sudah disamarkan; periksa nama orang secara manual)\n"]
    for group, sub in table.groupby("group", sort=False):
        lines.append(f"\n## {group}\n")
        for _, row in sub.iterrows():
            lines.append(f"- **post_id {row['post_id']}** | label {row['label']} | "
                         f"HS={row['HS']} AL={row['AL']} | konteks={row['context_needed']}")
            if row["context_needed"] == 1:
                shown = [c for c in PARENT_COLS if c in table.columns][-n_parents:]
                for col in shown:
                    if row[col]:
                        lines.append(f"  - {col}: {row[col]}")
            lines.append(f"  - unggahan sasaran: {row['target_text']}")
    (out_dir / "candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="contextual dataset (CSV)")
    parser.add_argument("--n", type=int, default=4, help="candidates per plain group")
    parser.add_argument("--n-per-type", type=int, default=2,
                        help="candidates per context_type in the implicit groups")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=220)
    parser.add_argument("--n-parents", type=int, default=2,
                        help="how many parent posts to show for context examples")
    parser.add_argument("--status-col", default="",
                        help="column holding Bulat/Mayoritas, if the file has one")
    parser.add_argument("--unanimous-only", action="store_true",
                        help="keep only posts whose status is Bulat (needs --status-col)")
    parser.add_argument("--out-dir", type=Path, default=Path("examples"))
    args = parser.parse_args()

    if args.unanimous_only and not args.status_col:
        raise SystemExit("--unanimous-only needs --status-col")
    df = load(args.csv)
    cands = build_candidates(df, args)
    if cands.empty:
        raise SystemExit("No candidates found. Try wider --min-chars / --max-chars.")
    write_outputs(cands, args.out_dir, args.n_parents)
    print(f"\n{len(cands)} candidates written to {args.out_dir}/candidates.csv and .md")


if __name__ == "__main__":
    main()
