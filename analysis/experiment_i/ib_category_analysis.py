"""Post-hoc analysis of Experiment I by hate speech category.

This script does NOT train or run any model. It only reads the saved
predictions.csv and probabilities.npy files under
results/runs/left_truncation_v2/experiment_i/{indobertweet,xlmr}/seed_*/,
joins the category columns from the raw file, and computes:

1. HS-class recall on the HS test posts: all, attribute-based, other
   invective/slander only, and (if n is large enough) each attribute category;
2. where the misses go (AL or N);
3. the recall difference, attribute-based minus other-only;
4. a sensitivity test: the same predictions re-scored against alternative
   gold labels, without retraining the model.

The unit of analysis is the test post. The five seeds are repeated runs on the
same posts, so confidence intervals are bootstrapped over posts (averaging
across seeds within each resample) rather than by stacking seeds. Wilson
intervals are used only for the seed-ensembled predictions.

Run from the repository root:
    python analysis/experiment_i/ib_category_analysis.py
Outputs are written to results/analysis/e1_category/ (not results/runs/, which
holds hash-indexed directories).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("N", "AL", "HS")  # probability column order; verified below
CID = {name: i for i, name in enumerate(CLASSES)}
N_ID, AL_ID, HS_ID = CID["N"], CID["AL"], CID["HS"]
BACKBONES = ("indobertweet", "xlmr")
ATTR = ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]
ATTR_NAMES = {"HS_Religion": "agama", "HS_Race": "ras",
              "HS_Physical": "fisik", "HS_Gender": "gender"}
CAT_COLS = ATTR + ["HS_Other"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", default="data/raw/re_dataset.csv")
    p.add_argument("--raw-text-col", default="Tweet")
    p.add_argument("--test", default="data/processed/ib_test.csv")
    p.add_argument("--cleaned", default="data/processed/ib_cleaned.csv",
                   help="dipakai hanya jika ib_test.csv tidak memuat text_raw, HS, Abusive")
    p.add_argument("--runs", default="results/runs/left_truncation_v2/experiment_i")
    p.add_argument("--out", default="results/analysis/e1_category")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-n", type=int, default=30,
                   help="n minimum agar subkelompok dilaporkan (pertimbangan penulis)")
    p.add_argument("--expected-rows", type=int, default=1910)
    return p.parse_args()


# ---------------------------------------------------------------- data
def load_test_with_categories(args: argparse.Namespace) -> pd.DataFrame:
    """Load ib_test.csv (row order preserved) and join the categories."""
    test = pd.read_csv(args.test)
    if len(test) != args.expected_rows:
        raise ValueError(f"{args.test} memuat {len(test)} baris; diharapkan {args.expected_rows}")
    if not {"clean_text", "label"}.issubset(test.columns):
        raise KeyError("ib_test.csv harus memuat clean_text dan label")

    need = {"text_raw", "HS", "Abusive"}
    if not need.issubset(test.columns):
        cleaned = pd.read_csv(args.cleaned)[["clean_text", "text_raw", "HS", "Abusive"]]
        test = test.drop(columns=[c for c in need if c in test.columns])
        test = test.merge(cleaned, on="clean_text", how="left", validate="m:1")
        if test[list(need)].isna().any().any():
            raise ValueError("Sebagian clean_text uji tidak ditemukan pada berkas bersih")

    raw = pd.read_csv(args.raw, encoding="latin-1").rename(
        columns={args.raw_text_col: "text_raw"})
    keys = ["key", "HS", "Abusive"]
    for df in (raw, test):
        df["key"] = df["text_raw"].astype(str).str.strip()
    lookup = raw[keys + CAT_COLS + ["HS_Weak"]].drop_duplicates()
    ambiguous = lookup.duplicated(subset=keys, keep=False)
    print(f"Kunci dengan profil kategori berbeda (salinan pertama dipakai): "
          f"{lookup.loc[ambiguous, 'key'].nunique()}")
    lookup = lookup.drop_duplicates(subset=keys, keep="first")

    n_before = len(test)
    test = test.merge(lookup, on=keys, how="left", validate="m:1", indicator=True)
    if len(test) != n_before or (test["_merge"] != "both").any():
        bad = test.loc[test["_merge"] != "both", "text_raw"].head(10).to_string()
        raise ValueError(f"Baris uji tanpa pasangan kategori:\n{bad}")
    test = test.drop(columns="_merge").reset_index(drop=True)

    derived = np.where(test["HS"] == 1, "HS", np.where(test["Abusive"] == 1, "AL", "N"))
    if not np.array_equal(derived, test["label"].astype(str).to_numpy()):
        raise ValueError("label pada ib_test.csv tidak sesuai aturan prioritas HS/Abusive")
    return test


def load_runs(root: Path, backbone: str, y_str: np.ndarray):
    """Load per-seed predictions and verify alignment with the test file."""
    dirs = sorted((root / backbone).glob("seed_*"), key=lambda p: int(p.name.split("_")[1]))
    if not dirs:
        raise FileNotFoundError(f"Tidak ada seed_* pada {root / backbone}")
    seeds, preds, probs = [], [], []
    for d in dirs:
        df = pd.read_csv(d / "predictions.csv")
        if not np.array_equal(df["row_id"].to_numpy(), np.arange(len(y_str))):
            raise ValueError(f"{d}: row_id bukan 0..n-1 sesuai urutan berkas uji")
        if not np.array_equal(df["y_true"].astype(str).to_numpy(), y_str):
            raise ValueError(f"{d}: y_true tidak sama dengan label ib_test.csv")
        yp = df["y_pred"].astype(str).map(CID)
        if yp.isna().any():
            raise ValueError(f"{d}: y_pred memuat label di luar {CLASSES}")
        p = np.load(d / "probabilities.npy", allow_pickle=False)
        if not np.array_equal(p.argmax(axis=1), yp.to_numpy()):
            raise ValueError(f"{d}: argmax probabilitas != y_pred; periksa urutan CLASSES")
        seeds.append(int(d.name.split("_")[1]))
        preds.append(yp.to_numpy(dtype=np.int64))
        probs.append(p)
    return seeds, np.stack(preds), np.stack(probs)


# ------------------------------------------------------------- metrics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """cm[..., true, pred] -> per-class F1 (0 when the denominator is zero)."""
    tp = np.einsum("...ii->...i", cm)
    fp = cm.sum(axis=-2) - tp
    fn = cm.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def cm_single(y_true: np.ndarray, y_pred: np.ndarray, keep: np.ndarray) -> np.ndarray:
    cells = (y_true * 3 + y_pred)[keep]
    return np.bincount(cells, minlength=9).reshape(3, 3).astype(float)


def boot_ratio(num, den, g, idx):
    """Weighted ratio sum(num*g)/sum(den*g) for each index resample."""
    ng = (num * g)[idx].sum(axis=1)
    dg = (den * g)[idx].sum(axis=1)
    return np.where(dg > 0, ng / np.where(dg > 0, dg, 1), np.nan)


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------- recall by category
def recall_analysis(test, preds, probs, backbone, rng, args):
    y = test["label"].map(CID).to_numpy()
    hs = np.flatnonzero(y == HS_ID)
    n_hs = len(hs)
    attr_any = (test[ATTR].sum(axis=1) > 0).to_numpy()[hs]
    uncategorised = int(((test[CAT_COLS].sum(axis=1) == 0).to_numpy()[hs]).sum())
    if uncategorised:
        print(f"PERINGATAN: {uncategorised} unggahan HS tanpa kategori apa pun")

    groups = {"Semua HS": np.ones(n_hs, dtype=bool),
              "Berbasis atribut": attr_any,
              "Hanya makian/fitnah lainnya": ~attr_any}
    for col in ATTR:
        groups[f"Kategori: {ATTR_NAMES[col]}"] = (test[col] == 1).to_numpy()[hs]

    p_hs = preds[:, hs]                                  # (seed, n_hs)
    hit = (p_hs == HS_ID).astype(float)
    to_al = (p_hs == AL_ID).astype(float)
    to_n = (p_hs == N_ID).astype(float)
    ens = probs.mean(axis=0).argmax(axis=1)[hs]
    hit_m, al_m, n_m = hit.mean(0), to_al.mean(0), to_n.mean(0)
    ones = np.ones(n_hs)

    idx = rng.integers(0, n_hs, size=(args.n_boot, n_hs))
    rec_rows, miss_rows, boot_recall = [], [], {}
    for name, g in groups.items():
        gf = g.astype(float)
        n = int(g.sum())
        per_seed = (hit[:, g].mean(axis=1) if n else np.full(len(hit), np.nan))
        b = boot_ratio(hit_m, ones, gf, idx)
        boot_recall[name] = b
        k_ens = int((ens[g] == HS_ID).sum())
        w_lo, w_hi = wilson(k_ens, n)
        lo, hi = ci(b) if n else (np.nan, np.nan)
        rec_rows.append({
            "backbone": backbone, "group": name, "n_posts": n,
            "reportable": n >= args.min_n,
            "recall_seed_mean": float(per_seed.mean()) if n else np.nan,
            "recall_seed_sd": float(per_seed.std(ddof=1)) if n else np.nan,
            "boot_lo": lo, "boot_hi": hi,
            "recall_ensemble": k_ens / n if n else np.nan,
            "wilson_lo": w_lo, "wilson_hi": w_hi,
        })
        miss_w = al_m + n_m
        share_b = boot_ratio(al_m, miss_w, gf, idx)
        denom = float((miss_w * gf).sum())
        s_lo, s_hi = ci(share_b) if n and denom > 0 else (np.nan, np.nan)
        miss_rows.append({
            "backbone": backbone, "group": name, "n_posts": n,
            "reportable": n >= args.min_n,
            "mean_misses": float((miss_w * gf).sum()),
            "mean_to_AL": float((al_m * gf).sum()),
            "mean_to_N": float((n_m * gf).sum()),
            "share_to_AL": float((al_m * gf).sum() / denom) if denom > 0 else np.nan,
            "boot_lo": s_lo, "boot_hi": s_hi,
        })

    diff = boot_recall["Berbasis atribut"] - boot_recall["Hanya makian/fitnah lainnya"]
    d_lo, d_hi = ci(diff)
    r = {x["group"]: x["recall_seed_mean"] for x in rec_rows}
    gap_row = {"backbone": backbone,
               "recall_attr_minus_other": r["Berbasis atribut"] - r["Hanya makian/fitnah lainnya"],
               "boot_lo": d_lo, "boot_hi": d_hi,
               "ci_excludes_zero": bool(d_lo > 0 or d_hi < 0)}
    return rec_rows, miss_rows, gap_row


# ---------------------------------------------------- sensitivity
def gold_variants(test):
    y = test["label"].map(CID).to_numpy()
    attr_any = (test[ATTR].sum(axis=1) > 0).to_numpy()
    other = (y == HS_ID) & ~attr_any
    abus = (test["Abusive"] == 1).to_numpy()
    base = y.copy()
    s1 = y.copy(); s1[other & abus] = AL_ID
    keep1 = ~(other & ~abus)
    s2 = s1.copy(); s2[other & ~abus] = N_ID
    s3 = s1.copy(); s3[other & ~abus] = AL_ID
    all_true = np.ones(len(y), dtype=bool)
    return {
        "S0 asli": (base, all_true),
        "S1 lainnya&bukan-abusif dikeluarkan": (s1, keep1),
        "S2 lainnya&bukan-abusif jadi N": (s2, all_true),
        "S3 lainnya&bukan-abusif jadi AL": (s3, all_true),
    }


def sensitivity(test, preds, probs, backbone, rng, args):
    variants = gold_variants(test)
    ens = probs.mean(axis=0).argmax(axis=1)
    n = len(test)
    onehots, keeps = {}, {}
    for vname, (gold, keep) in variants.items():
        cells = gold * 3 + ens
        oh = np.zeros((n, 9), dtype=np.float32)
        oh[np.arange(n), cells] = 1.0
        onehots[vname], keeps[vname] = oh, keep.astype(np.float32)

    boot = {v: [] for v in variants}
    done = 0
    while done < args.n_boot:
        m = min(1000, args.n_boot - done)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=m).astype(np.float32)
        for v in variants:
            cm = ((w * keeps[v]) @ onehots[v]).reshape(m, 3, 3)
            boot[v].append(f1_from_cm(cm))
        done += m
    boot = {v: np.concatenate(b) for v, b in boot.items()}   # (B, 3)

    rows = []
    base_boot = boot["S0 asli"].mean(axis=1)
    for v, (gold, keep) in variants.items():
        seed_f1 = np.stack([f1_from_cm(cm_single(gold, p, keep)) for p in preds])
        macro_seed = seed_f1.mean(axis=1)
        ens_f1 = f1_from_cm(cm_single(gold, ens, keep))
        mb = boot[v].mean(axis=1)
        lo, hi = ci(mb)
        delta = mb - base_boot
        dlo, dhi = ci(delta)
        rows.append({
            "backbone": backbone, "variant": v, "n_evaluated": int(keep.sum()),
            "macro_f1_seed_mean": float(macro_seed.mean()),
            "macro_f1_seed_sd": float(macro_seed.std(ddof=1)),
            "macro_f1_ensemble": float(ens_f1.mean()),
            "boot_lo": lo, "boot_hi": hi,
            "delta_vs_S0": float(ens_f1.mean() - f1_from_cm(
                cm_single(variants["S0 asli"][0], ens, variants["S0 asli"][1])).mean()),
            "delta_lo": dlo, "delta_hi": dhi,
            "f1_N": float(ens_f1[N_ID]), "f1_AL": float(ens_f1[AL_ID]),
            "f1_HS": float(ens_f1[HS_ID]),
        })
    return rows


def crosscheck_seed_metrics(root: Path, backbone, seeds, preds, y):
    """Compare per-seed S0 macro-F1 with evaluation/e1_seed_metrics.csv."""
    path = root / "evaluation" / "e1_seed_metrics.csv"
    if not path.is_file():
        print(f"(lewati) {path} tidak ada")
        return
    ref = pd.read_csv(path)
    if not {"backbone", "seed", "macro_f1"}.issubset(ref.columns):
        print(f"(lewati) kolom {path.name}: {list(ref.columns)}")
        return
    keep = np.ones(len(y), dtype=bool)
    for s, p in zip(seeds, preds):
        mine = f1_from_cm(cm_single(y, p, keep)).mean()
        row = ref[(ref["backbone"] == backbone) & (ref["seed"] == s)]
        if len(row) != 1 or abs(float(row["macro_f1"].iloc[0]) - mine) > 1e-6:
            raise ValueError(f"macro-F1 {backbone} seed {s} tidak cocok dengan {path.name}")
    print(f"Cocok dengan e1_seed_metrics.csv: {backbone}")


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.runs)

    test = load_test_with_categories(args)
    y = test["label"].map(CID).to_numpy()
    y_str = test["label"].astype(str).to_numpy()
    hs = test["label"] == "HS"
    attr_any = test[ATTR].sum(axis=1) > 0
    print(f"Uji: {len(test)} unggahan; HS = {int(hs.sum())}; "
          f"berbasis atribut = {int((hs & attr_any).sum())}; "
          f"hanya makian/fitnah = {int((hs & ~attr_any).sum())}")

    rng = np.random.default_rng(args.seed)
    rec, miss, gap, sens = [], [], [], []
    for backbone in BACKBONES:
        seeds, preds, probs = load_runs(root, backbone, y_str)
        print(f"{backbone}: seed {seeds}")
        crosscheck_seed_metrics(root, backbone, seeds, preds, y)
        r, m, g = recall_analysis(test, preds, probs, backbone, rng, args)
        rec += r; miss += m; gap.append(g)
        sens += sensitivity(test, preds, probs, backbone, rng, args)

    tables = {"e1_category_recall.csv": rec, "e1_category_misses.csv": miss,
              "e1_category_gap.csv": gap, "e1_sensitivity.csv": sens}
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    for name, rows in tables.items():
        df = pd.DataFrame(rows)
        df.to_csv(out / name, index=False)
        print(f"\n== {name} ==")
        print(df.round(4).to_string(index=False))
    print(f"\nKeluaran: {out}")


if __name__ == "__main__":
    main()
