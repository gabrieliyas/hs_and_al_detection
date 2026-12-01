import pandas as pd

# Benchmark: overlap between the two source indicators (raw file)
raw = pd.read_csv("data/raw/re_dataset.csv", encoding="latin-1")
print(raw.columns.tolist())
print(pd.crosstab(raw["HS"], raw["Abusive"], margins=True))

# Same table on the exact 12,733 cleaned rows, if the cleaned file keeps the indicators
clean = pd.read_csv("data/processed/ib_cleaned.csv")
print(clean.columns.tolist())
if {"HS", "Abusive"} <= set(clean.columns):
    print(pd.crosstab(clean["HS"], clean["Abusive"], margins=True))

# Contextual dataset
ctx = pd.read_csv("data/processed/ctx_cleaned.csv")
print(pd.crosstab(ctx["HS"], ctx["AL"], margins=True))