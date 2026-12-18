"""Tabel 3.7 versi bersih: gabungkan kolom kategori dari berkas mentah."""
import pandas as pd

RAW_PATH = "data/raw/re_dataset.csv"
CLEANED_PATH = "data/processed/ib_cleaned.csv"
TEXT_COL = "Tweet"  # nama kolom teks pada berkas mentah; cek raw.columns
ATTR = ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]
CATS = ATTR + ["HS_Other", "HS_Weak"]

raw = pd.read_csv(RAW_PATH, encoding="latin-1")
cleaned = pd.read_csv(CLEANED_PATH)
raw = raw.rename(columns={TEXT_COL: "text_raw"})

# Kunci gabung: teks asli tanpa spasi di tepi (dilakukan di kedua sisi)
for df in (raw, cleaned):
    df["key"] = df["text_raw"].astype(str).str.strip()

keys = ["key", "HS", "Abusive"]
lookup = raw[keys + CATS].drop_duplicates()

# Teks yang sama tetapi nilai kategorinya berbeda antar salinan
ambiguous = lookup.duplicated(subset=keys, keep=False)
print("Kunci dengan profil kategori berbeda:",
      lookup.loc[ambiguous, "key"].nunique())
lookup = lookup.drop_duplicates(subset=keys, keep="first")

merged = cleaned.merge(lookup, on=keys, how="left",
                       validate="m:1", indicator=True)
print(merged["_merge"].value_counts())

unmatched = merged["_merge"] != "both"
if unmatched.any():
    print(merged.loc[unmatched, "text_raw"].head(10).to_string())
    raise SystemExit("Ada baris tanpa pasangan; jangan lanjut.")
assert len(merged) == len(cleaned)

# Tabel 3.7: hanya unggahan ujaran kebencian (HS = 1)
hs = merged[merged["HS"] == 1].copy()
print("Jumlah HS:", len(hs))  # harus 5376
hs["kategori"] = (hs[ATTR].sum(axis=1) > 0).map(
    {True: "Berbasis atribut", False: "Hanya makian/fitnah lainnya"})
print(pd.crosstab(hs["kategori"], hs["Abusive"], margins=True))
print("HS_Weak = 1:", int(hs["HS_Weak"].sum()))