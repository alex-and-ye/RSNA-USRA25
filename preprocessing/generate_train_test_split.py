#!/usr/bin/env python3
"""Generate patient‑level train / test splits for RSNA Breast Cancer Detection.

This script reads **train.csv**, cleans & encodes metadata, then exports three
independent sets of splits under ``data_splits/``:

* ``standard`` – all patients (random 90 % / 10 %)
* ``hard``     – only rows labelled *cancer* **or** *difficult_negative_case*
* ``easy``     – only *non‑difficult negatives*

Each folder contains
``train_split.csv`` and ``test_split.csv``
"""

from pathlib import Path
from typing import List

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# -----------------------------------------------------------------------------
# Configuration ----------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "data_splits"
TEST_RATIO = 0.10           # 10 % of patients → test set
RANDOM_STATE = 42           # Reproducibility seed

# Column groups ---------------------------------------------------------------
CATEGORICAL_LABEL_COLS: List[str] = [
    "cancer",
    "biopsy",
    "invasive",
    "difficult_negative_case",
]

ONE_HOT_BASE_COLS: List[str] = [
    "laterality",
    "view",
    "implant",
    "machine_id",
    "site_id",
]
# -----------------------------------------------------------------------------


def encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Label‑encode binary columns → int8 (in‑place on a *copy*)."""
    df = df.copy()
    for col in CATEGORICAL_LABEL_COLS:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        encoded = le.fit_transform(df[col].astype(str))  # numpy array of ints
        # Assign via fresh Series to avoid dtype warning (bool → int8)
        df[col] = pd.Series(encoded, index=df.index, dtype="int8")
    return df


def normalise_age(df: pd.DataFrame) -> pd.DataFrame:
    """Z‑score normalisation for the *age* column (if present)."""
    if "age" not in df.columns:
        return df
    df = df.copy()
    df["age"] = (df["age"] - df["age"].mean()) / df["age"].std()
    return df


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One‑hot encode categorical metadata columns (picks prefixes itself)."""
    cols = [c for c in ONE_HOT_BASE_COLS if c in df.columns]
    if not cols:
        return df
    one_hot = pd.get_dummies(df[cols], dtype="uint8")
    return pd.concat([df.drop(columns=cols), one_hot], axis=1)


def get_split(meta_df: pd.DataFrame, prefix: str = "standard") -> None:
    """Create patient‑level train/test splits and save to ``data_splits``."""

    # Fresh copy to avoid side‑effects
    df = meta_df.copy()

    # 1️⃣  Patient‑level split (no leakage) ---------------------------------
    patients = df["patient_id"].unique()
    train_pat, test_pat = train_test_split(
        patients, test_size=TEST_RATIO, random_state=RANDOM_STATE
    )

    # 2️⃣  Encoding + normalisation ----------------------------------------
    df = encode_binary_columns(df)
    df = normalise_age(df)
    df = one_hot_encode(df)

    # 3️⃣  Assemble frames ---------------------------------------------------
    train_df = df[df["patient_id"].isin(train_pat)].copy()
    test_df = df[df["patient_id"].isin(test_pat)].copy()

    # 4️⃣  Persist -----------------------------------------------------------
    out_dir = OUTPUT_DIR / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train_split.csv", index=False)
    test_df.to_csv(out_dir / "test_split.csv", index=False)

    # Simple relative path for logging (POSIX style)
    print(f"✅  Saved {prefix} splits → {out_dir.as_posix()}")


# -----------------------------------------------------------------------------
# Entry‑point ------------------------------------------------------------------
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    raw_df = pd.read_csv("train.csv")

    # Fill + cast IDs to *category* ----------------------------------------
    for col in ("site_id", "machine_id"):
        if col in raw_df.columns:
            raw_df[col] = raw_df[col].fillna(-1).astype(int).astype("category")

    # STANDARD --------------------------------------------------------------
    get_split(raw_df, "standard")

    # HARD (cancer OR difficult_negative_case) ------------------------------
    hard_df = raw_df[(raw_df.get("difficult_negative_case", 0) == 1) |
                     (raw_df.get("cancer", 0) == 1)].copy()
    get_split(hard_df, "hard")

    # EASY (non‑difficult negatives) ---------------------------------------
    easy_df = raw_df[raw_df.get("difficult_negative_case", 0) == 0].copy()
    get_split(easy_df, "easy")
