"""Audit how many AL posts contain an abusive word or phrase.

Why: the benchmark's Abusive label is wording-based (Ibrohim & Budi, 2019),
whereas the contextual AL indicator also counts demeaning mockery without a
crude word. This audit measures how large that difference is in the contextual
dataset. It is a descriptive check, not a relabelling step.

Two steps, run from the repository root.

1. Draw a blind coding sheet (100 AL posts + 100 N posts, shuffled, labels
   hidden):
       python al_lexical_audit.py draw data/raw/contextual_dataset.csv

   This writes audit/coding_sheet.csv (post_id, text, an empty column
   has_abusive_word) and audit/key.csv (post_id, label). Open the coding sheet
   and fill has_abusive_word with 1 or 0 for every row, WITHOUT opening key.csv.

   Coding rule: 1 if the target post itself contains a profane, vulgar or
   insulting word or phrase (including animal names, professions or body terms
   used as insults); 0 otherwise. Code the wording only. Do not judge whether
   the post is abusive as a whole.

2. Summarise:
       python al_lexical_audit.py summarize

   This joins the key and prints, for each class, the share of posts coded 1
   with a 95% Wilson interval. The N posts are the control: if many of them are
   coded 1, your coding rule differs from the one in the guideline.

Limits to report: one coder, a sample of 100 AL posts (about +/-9 points at a
true share near 50%), and a coding rule written for this audit.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "neither": "N", "abusive_language": "AL", "hate_speech": "HS",
    "N": "N", "AL": "AL", "HS": "HS",
}
AUDIT_DIR = Path("audit")
MENTION = re.compile(r"@\w+")
URL = re.compile(r"https?://\S+|www\.\S+")


def mask(text: object) -> str:
    """Mask user names and links so the sheet can be shared."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", MENTION.sub("@pengguna", URL.sub("[tautan]", text))).strip()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def draw(args: argparse.Namespace) -> None:
    """Write the blind coding sheet and the separate key."""
    df = pd.read_csv(args.csv)
    df["label"] = df["label"].map(LABEL_MAP)
    pools = {"AL": df[df["label"] == "AL"], "N": df[df["label"] == "N"]}
    parts = [pool.sample(n=min(args.n, len(pool)), random_state=args.seed)
             for pool in pools.values()]
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed)  # shuffle
    AUDIT_DIR.mkdir(exist_ok=True)
    sheet = pd.DataFrame({
        "post_id": sample["post_id"],
        "target_text": sample["target_text"].map(mask),
        "has_abusive_word": "",
    })
    sheet.to_csv(AUDIT_DIR / "coding_sheet.csv", index=False)
    sample[["post_id", "label"]].to_csv(AUDIT_DIR / "key.csv", index=False)
    print(f"Wrote {len(sheet)} rows to {AUDIT_DIR}/coding_sheet.csv and the key to "
          f"{AUDIT_DIR}/key.csv. Do not open key.csv before coding.")


def report(name: str, sub: pd.DataFrame) -> None:
    """Print one share with its Wilson interval."""
    k, n = int(sub["has_abusive_word"].sum()), len(sub)
    lo, hi = wilson(k, n)
    print(f"  {name}: {k}/{n} = {100 * k / n:.1f}%  (95% CI {100 * lo:.1f} to {100 * hi:.1f})")


def summarize(args: argparse.Namespace) -> None:
    """Join the coded sheet with the key and print shares with intervals.

    Pass --csv (the contextual dataset) to also split the AL posts by
    context_needed. Do NOT run `draw` again: it overwrites the coded sheet.
    """
    sheet = pd.read_csv(AUDIT_DIR / "coding_sheet.csv")
    key = pd.read_csv(AUDIT_DIR / "key.csv")
    coded = sheet["has_abusive_word"]
    if coded.isna().any() or not coded.isin([0, 1]).all():
        raise SystemExit("has_abusive_word must be 0 or 1 in every row.")
    merged = sheet.merge(key, on="post_id")
    print("Share of posts whose target text contains an abusive word or phrase\n")
    for label, sub in merged.groupby("label"):
        report(label, sub)
    if args.csv:
        extra = pd.read_csv(args.csv)[["post_id", "context_needed"]]
        al = merged[merged["label"] == "AL"].merge(extra, on="post_id")
        print("\nAL posts split by context_needed (0 = explicit, 1 = needs context)\n")
        for flag, sub in al.groupby("context_needed"):
            report(f"context_needed = {flag}", sub)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_draw = sub.add_parser("draw", help="draw the blind coding sheet")
    p_draw.add_argument("csv", type=Path)
    p_draw.add_argument("--n", type=int, default=100, help="posts per class")
    p_draw.add_argument("--seed", type=int, default=42)
    p_draw.set_defaults(func=draw)
    p_sum = sub.add_parser("summarize", help="summarise the coded sheet")
    p_sum.add_argument("--csv", type=Path, default=None,
                       help="contextual dataset, to split AL posts by context_needed")
    p_sum.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
