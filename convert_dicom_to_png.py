"""
DICOM to PNG Batch Converter
----------------------------

This script recursively scans a root input directory (e.g., CMMD) for DICOM (.dcm) files
and converts them into 512×512 grayscale PNG images.

Features:
- Uses dicomsdl for efficient DICOM loading
- Applies VOI LUT rescaling using Rescale Slope and Intercept (if available)
- Normalizes pixel intensities to the 0–255 range
- Resizes while preserving aspect ratio and pads to square (512×512)
- Saves PNGs into per-patient folders (e.g., D1-0001, D2-0002) under the output directory
- Removes all inner folder nesting in the output
- Skips files already processed
- Displays a tqdm progress bar during conversion

Usage:
    python convert_dicom_to_png.py --input CMMD --output external_PNG_512 --size 512

Dependencies:
    - dicomsdl
    - opencv-python (cv2)
    - numpy
    - tqdm
"""

import os
import cv2
import numpy as np
import dicomsdl
from tqdm import tqdm
import argparse

def load_dicom_image(path):
    ds = dicomsdl.open(path)
    pixel_array = ds.pixelData()

    try:
        intercept = ds.get('0028,1052', 0.0)
        slope = ds.get('0028,1053', 1.0)
        pixel_array = pixel_array * slope + intercept
    except Exception:
        pass

    return pixel_array.astype(np.float32)

def normalize_to_uint8(img):
    img = img - np.min(img)
    if np.max(img) != 0:
        img = img / np.max(img)
    img = (img * 255).astype(np.uint8)
    return img

def resize_and_pad(img, target_size=512):
    h, w = img.shape
    if h > w:
        new_h = target_size
        new_w = int(w * (target_size / h))
    else:
        new_w = target_size
        new_h = int(h * (target_size / w))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((target_size, target_size), dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return padded

def collect_dicom_paths(input_dir):
    dicom_paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith('.dcm'):
                dicom_paths.append(os.path.join(root, f))
    return dicom_paths

def convert_folder(input_dir, output_dir, size=512):
    os.makedirs(output_dir, exist_ok=True)

    dicom_paths = collect_dicom_paths(input_dir)

    for in_path in tqdm(dicom_paths, desc="Converting DICOMs"):
        # Example: CMMD/D1-0001/some/inner/folder/1.dcm
        rel_path = os.path.relpath(in_path, input_dir)
        parts = rel_path.split(os.sep)

        if len(parts) < 2:
            continue  # Not deep enough (should be under at least one patient folder)

        patient_folder = parts[0]  # e.g., D1-0001, D2-0002
        output_subdir = os.path.join(output_dir, patient_folder)
        os.makedirs(output_subdir, exist_ok=True)

        output_filename = os.path.splitext(os.path.basename(in_path))[0] + ".png"
        output_path = os.path.join(output_subdir, output_filename)

        if os.path.exists(output_path):
            continue

        try:
            img = load_dicom_image(in_path)
            img = normalize_to_uint8(img)
            img = resize_and_pad(img, target_size=size)
            cv2.imwrite(output_path, img)
        except Exception as e:
            print(f"Failed to convert {in_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DICOMs to PNGs using dicomsdl, preserving top-level folders.")
    parser.add_argument("--input", required=True, help="Input root folder (e.g., CMMD)")
    parser.add_argument("--output", required=True, help="Output root folder")
    parser.add_argument("--size", type=int, default=512, help="Output image size (default: 512x512)")
    args = parser.parse_args()

    convert_folder(args.input, args.output, size=args.size)
