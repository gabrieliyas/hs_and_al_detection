import pandas as pd

raw = pd.read_csv("data/raw/re_dataset.csv", encoding="latin-1")

hs = raw[raw["HS"] == 1]
attr_cols = ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]
no_attr = hs[attr_cols].sum(axis=1) == 0
print(no_attr.sum(), len(hs), hs.loc[no_attr, "HS_Other"].sum())