"""Cross-tabulate hate speech categories on the cleaned benchmark.

Joins the category columns of the raw file back onto the cleaned file using
the original text, HS and Abusive. No file is modified.

Run from the repository root:
    python analysis/data_checks/ib_category_audit.py
"""
import pandas as pd

RAW_PATH = "data/raw/re_dataset.csv"
CLEANED_PATH = "data/processed/ib_cleaned.csv"
TEXT_COL = "Tweet"  # name of the text column in the raw file
ATTR = ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]
CATS = ATTR + ["HS_Other", "HS_Weak"]

raw = pd.read_csv(RAW_PATH, encoding="latin-1")
cleaned = pd.read_csv(CLEANED_PATH)
raw = raw.rename(columns={TEXT_COL: "text_raw"})

# Join key: original text without surrounding whitespace (both sides)
for df in (raw, cleaned):
    df["key"] = df["text_raw"].astype(str).str.strip()

keys = ["key", "HS", "Abusive"]
lookup = raw[keys + CATS].drop_duplicates()

# Identical texts whose category values differ between copies
ambiguous = lookup.duplicated(subset=keys, keep=False)
print("Keys with differing category profiles:",
      lookup.loc[ambiguous, "key"].nunique())
lookup = lookup.drop_duplicates(subset=keys, keep="first")

merged = cleaned.merge(lookup, on=keys, how="left",
                       validate="m:1", indicator=True)
print(merged["_merge"].value_counts())

unmatched = merged["_merge"] != "both"
if unmatched.any():
    print(merged.loc[unmatched, "text_raw"].head(10).to_string())
    raise SystemExit("Some rows have no match; stopping.")
assert len(merged) == len(cleaned)

# Hate speech posts only (HS = 1)
hs = merged[merged["HS"] == 1].copy()
print("HS rows:", len(hs))  # expected: 5376
hs["category"] = (hs[ATTR].sum(axis=1) > 0).map(
    {True: "Attribute-based", False: "Other invective/slander only"})
print(pd.crosstab(hs["category"], hs["Abusive"], margins=True))
print("HS_Weak = 1:", int(hs["HS_Weak"].sum()))
