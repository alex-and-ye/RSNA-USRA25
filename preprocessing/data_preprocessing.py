from pathlib import Path

from GMIC.src.cropping.crop_mammogram import crop_mammogram_one_image
from tqdm import tqdm
import pandas as pd
import cv2

"""
Updated preprocessing script for the PNG‑only RSNA breast‑cancer dataset.

Changes  ⇢
* **Removed** every DICOM‑specific dependency (`pydicom`, `convert_dcm_to_png`).
* **Recursively walks** `DATA_DIR` to find all PNGs (mirrors sub‑dir layout in `OUTPUT_DIR`).
* **Keeps** the CLAHE / bilateral / denoise pipeline and GMIC breast‑cropping.
* **Renamed** `get_pngs` → `process_pngs` to reflect its role.
* **Derives** `image_id` directly from the file stem; adjust if your naming differs.
"""

# ---------------------------------------------------------------------------
# CONFIG --------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw_png"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "processed_data"
PRE_CROP_SIZE = 1024  #  reserved for future use
POST_CROP_SIZE = 224  #  reserved for future use
# ---------------------------------------------------------------------------

def denoise(img, strength: int = 4, window_size: int = 11, window_search: int = 22):
    """Small wrapper around OpenCV's fast NLM denoiser."""
    return cv2.fastNlMeansDenoising(img, None, strength, window_size, window_search)


def bilateral_filtering(img):
    """Edge‑preserving smoothing."""
    return cv2.bilateralFilter(img, 5, 20, 20)


def clahe(img, clip_limit: float = 4.5, tile_size: tuple[int, int] = (32, 32)):
    """Apply CLAHE to a *grayscale* image (expects uint8)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    return clahe.apply(img)


def make_square_resize(input_path: Path, expand: str):
    """Pad the image to square, run CLAHE + filters, and overwrite it."""
    img = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[WARN] Could not load {input_path}")
        return False

    h, w = img.shape
    size = max(h, w)
    pad_left = size - w if expand == "L" else 0
    pad_right = size - w if expand != "L" else 0

    img = cv2.copyMakeBorder(img, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(img, (size, size))

    img = clahe(img)
    img = bilateral_filtering(img)
    img = denoise(img)

    cv2.imwrite(str(input_path), img)
    return True


# ---------------------------------------------------------------------------
# MAIN PIPELINE --------------------------------------------------------------

def process_pngs(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR):
    """Walk *data_dir*, crop + post‑process every PNG into *output_dir*."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata (laterality ↔ image_id) once
    train_csv = data_dir.parent.parent / "train.csv"  # adjust if located elsewhere
    if not train_csv.exists():
        raise FileNotFoundError("train.csv /home/student/yermakoa/Documents/RSNABreastCancerDetection/src/data_preprocessing.pynot found – needed for laterality / labels.")
    df = pd.read_csv(train_csv)

    png_paths: list[Path] = [p for p in data_dir.rglob("*.png")]
    print(f"Found {len(png_paths)} PNGs under {data_dir}")

    for src_path in tqdm(png_paths, desc="Pre‑processing PNGs"):
        # Build mirror path inside output_dir
        rel_path = src_path.relative_to(data_dir)
        dst_path = output_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        # Copy first so we never modify the raw data
        if not dst_path.exists():
            dst_path.write_bytes(src_path.read_bytes())

        # ---- metadata for cropping -------------------------------------------------
        try:
            image_id = int(src_path.stem.split("_")[-1])  # e.g. 123456.png or image_123456.png
        except ValueError:
            print(f"[WARN] Could not parse image_id from {src_path.name}; skipping crop")
            image_id = None

        laterality = "UNKNOWN"
        if image_id is not None and "image_id" in df.columns:
            row = df.loc[df["image_id"] == image_id]
            if not row.empty:
                laterality = row["laterality"].values[0]

        meta = {
            "image_id": image_id or -1,
            "horizontal_flip": "NO",
            "side": laterality if laterality in {"L", "R"} else "L",
        }

        # ---- GMIC crop -------------------------------------------------------------
        try:
            crop_mammogram_one_image(meta, str(dst_path), str(dst_path), 50, 15)
        except Exception as e:
            print(f"[WARN] GMIC crop failed on {src_path}: {e}")

        # ---- Resize / square pad ---------------------------------------------------
        make_square_resize(dst_path, meta["side"])


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    process_pngs()
