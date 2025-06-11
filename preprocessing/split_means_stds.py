#!/usr/bin/env python3
#!/usr/bin/env python3
"""Compute per‑pixel global **mean** and **std** for each training split.

For every *train_split.csv* found under a given *split directory* (e.g.
``data_splits/standard/``) the script

1. Scans **processed_data/** once and builds an in‑memory lookup table
   ``{image_id: Path}`` so we can access images quickly without Python *O(n²)*
   directory walking.
2. Reads the *train_split.csv* and accumulates the sum and squared‑sum of all
   pixel values (uint8 0‒255) after resizing to 512×512.
3. Writes the integer *mean* and *std* to ``mean_std.txt`` in the same folder.

The script gracefully warns if an image referenced in *train_split.csv* cannot
be found, rather than crashing, and reports progress with *tqdm*.

Run **after** `data_preprocessing.py` and `generate_train_test_split.py`.

"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from tqdm import tqdm

# Allow Pillow to load files even if they’re truncated
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ---------------------------------------------------------------------------
# Paths & constants ----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent                # src/
PROCESSED_DIR = PROJECT_ROOT.parent / "processed_data"        # ../processed_data/
DATA_SPLITS_DIR = PROJECT_ROOT / "data_splits"               # src/data_splits/
TARGET_SIZE = (512, 512)
SPLITS = ("standard", "hard")
# ---------------------------------------------------------------------------

def build_image_lookup(root: Path) -> Dict[int, Path]:
    """Return ``{image_id: Path}`` for every ``*.png`` under *root*."""
    if not root.exists():
        raise FileNotFoundError(
            f"processed_data dir not found: {root}. Run data_preprocessing.py first."
        )
    lookup: Dict[int, Path] = {}
    for png in root.rglob("*.png"):
        try:
            image_id = int(png.stem.split("_")[-1])
        except ValueError:
            continue
        # keep the first occurrence only
        lookup.setdefault(image_id, png)
    return lookup


def compute_mean_std(split_dir: Path, img_lookup: Dict[int, Path]) -> None:
    """Compute µ & σ for the *train_split.csv* in *split_dir*. Writes mean_std.txt."""
    csv_path = split_dir / "train_split.csv"
    if not csv_path.exists():
        print(f"⚠️  {csv_path.relative_to(PROJECT_ROOT.parent)} missing – skipping.")
        return

    df = pd.read_csv(csv_path)
    if "image_id" not in df.columns:
        print(f"⚠️  'image_id' column missing in {csv_path.name}; skipping split.")
        return

    total_sum = total_sumsq = total_pixels = 0.0
    missing = corrupted = 0

    for img_id in tqdm(df["image_id"], desc=f"{split_dir.name} images"):
        path = img_lookup.get(int(img_id))
        if path is None:
            missing += 1
            continue
        try:
            img = Image.open(path).convert("L")
        except (UnidentifiedImageError, OSError):  # corrupted or unreadable
            corrupted += 1
            continue
        img = img.resize(TARGET_SIZE, Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        total_sum += arr.sum()
        total_sumsq += (arr ** 2).sum()
        total_pixels += arr.size

    if total_pixels == 0:
        print(f"⚠️  No usable images for {split_dir.name}. Skipped.")
        return

    mean = total_sum / total_pixels
    std = float(np.sqrt(total_sumsq / total_pixels - mean ** 2))

    out_path = split_dir / "mean_std.txt"
    out_path.write_text(f"{int(round(mean))}\n{int(round(std))}\n")
    print(
        f"✅  {split_dir.name}: mean={mean:.2f}, std={std:.2f} | "
        f"missing={missing}, corrupted={corrupted} → {out_path.relative_to(PROJECT_ROOT.parent)}"
    )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("🔍 Building image‑ID lookup …")
    img_lookup = build_image_lookup(PROCESSED_DIR)
    print(f"   Indexed {len(img_lookup):,} PNGs\n")

    for split in SPLITS:
        compute_mean_std(DATA_SPLITS_DIR / split, img_lookup)
