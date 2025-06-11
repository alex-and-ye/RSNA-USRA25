#!/usr/bin/env python3
"""Balance class distribution by *oversampling* the minority label.

After you generate the train/test splits (``generate_train_test_split.py``),
run this script to create **balanced versions** of each *train* split.  For
example, for the *standard* group it reads:

    data_splits/standard/train_split.csv

and writes:

    data_splits/standard/balanced_train_split.csv

The balancing strategy is **random oversampling**: the minority class rows are
sampled *with replacement* until both classes have equal counts.  The script
prints the class distribution before and after balancing for quick sanity
checks.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.utils import resample

# -----------------------------------------------------------------------------
# Configuration ----------------------------------------------------------------
RANDOM_STATE: int = 42          # Reproducibility seed
TARGET_COLUMN: str = "cancer"   # Column we balance on (0 = neg, 1 = pos)
SPLIT_FOLDERS: tuple[str, ...] = (
    "standard",
    "hard",
    # "easy",  # ← typically already skewed toward negatives; include if needed
)
BASE_DIR: Path = Path("data_splits")
# -----------------------------------------------------------------------------

def balance_train_split(split_dir: Path) -> None:
    """Balance the *train_split.csv* inside *split_dir* via oversampling.

    Parameters
    ----------
    split_dir : Path
        Folder that contains ``train_split.csv``.  The balanced file will be
        written as ``balanced_train_split.csv`` in the same folder.
    """

    train_csv = split_dir / "train_split.csv"
    if not train_csv.exists():
        print(f"⚠️  {train_csv} not found – skipping.")
        return

    # ------------------------------------------------------------------
    # Load & basic clean ------------------------------------------------
    # ------------------------------------------------------------------
    df = pd.read_csv(train_csv)
    df = df.dropna(subset=[TARGET_COLUMN])  # drop rows with missing label

    # ------------------------------------------------------------------
    # Inspect class distribution ---------------------------------------
    # ------------------------------------------------------------------
    counts = df[TARGET_COLUMN].value_counts().to_dict()
    if len(counts) != 2:
        print(f"⚠️  {train_csv} has {counts} distinct classes – expected 2. Skipping.")
        return
    majority_class = counts[max(counts, key=counts.get)]  # largest count value
    n_samples = max(counts.values())
    print(f"→ {split_dir.name}: before balancing  {counts}")

    # ------------------------------------------------------------------
    # Split into majority / minority -----------------------------------
    # ------------------------------------------------------------------
    df_majority = df[df[TARGET_COLUMN] == 0]
    df_minority = df[df[TARGET_COLUMN] == 1]

    # Oversample minority to match majority size
    df_min_upsampled = resample(
        df_minority,
        replace=True,
        n_samples=n_samples,
        random_state=RANDOM_STATE,
    )

    # Combine and shuffle
    df_balanced = pd.concat([df_majority, df_min_upsampled])
    df_balanced = df_balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # Confirm distribution after balancing
    balanced_counts = df_balanced[TARGET_COLUMN].value_counts().to_dict()
    print(f"→ {split_dir.name}: after  balancing  {balanced_counts}\n")

    # ------------------------------------------------------------------
    # Save ----------------------------------------------------------------
    out_csv = split_dir / "balanced_train_split.csv"
    df_balanced.to_csv(out_csv, index=False)
    print(f"✅  Saved balanced split → {out_csv.as_posix()}")


# -----------------------------------------------------------------------------
# Entry‑point ------------------------------------------------------------------
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for folder in SPLIT_FOLDERS:
        balance_train_split(BASE_DIR / folder)
