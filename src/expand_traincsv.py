import pandas as pd
import numpy as np
import os
from pathlib import Path


###############################################################################
# 1. MAIN DATASET PREPROCESSING
###############################################################################


def preprocess_main_dataset():
    """Preprocess the *RSNA main dataset* located at `train.csv`.

    The logic is identical to the original script – only wrapped in a function so
    we can call it from the `__main__` block below.
    """

    input_csv = 'train.csv'
    output_csv = 'train_expanded.csv'

    df = pd.read_csv(input_csv)

    # Step 1: Replace string booleans with integers
    df = df.replace({'False': 0, 'True': 1})

    # Step 2: Convert actual bool dtype columns to integers
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Step 3: Force convert specific columns to int (if not already)
    for col in ['implant', 'difficult_negative_case']:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Step 4: Fill missing numeric values with column mean (age only)
    if 'age' in df.columns:
        num_missing = df['age'].isna().sum()
        if num_missing > 0:
            mean_val = df['age'].mean()
            df['age'] = df['age'].fillna(mean_val)
            print(f"[Main] Filled {num_missing} missing values in 'age' with mean: {mean_val:.2f}")

    # Step 5: One-hot encode categorical columns
    categorical_cols = ['site_id', 'laterality', 'view', 'machine_id']
    df = pd.get_dummies(df, columns=categorical_cols,
                         prefix=[f"{col}_id" if col == 'site_id' else col for col in categorical_cols])

    # Ensure any remaining string booleans are numeric
    df = df.replace({'False': 0, 'True': 1})
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Normalise age (z-score)
    if 'age' in df.columns:
        df['age'] = (df['age'] - df['age'].mean()) / df['age'].std()

    # Save
    df.to_csv(output_csv, index=False)
    print(f"[Main] Preprocessed data saved to {output_csv}")


###############################################################################
# 2. EXTERNAL DATASET PREPROCESSING
###############################################################################


def preprocess_external_dataset():
    """Preprocess an *external* dataset with the column `classification` (Benign/Malignant).

    Expected CSV structure (example columns):
        ID1, LeftRight, Age, number, abnormality, classification, subtype, ...

    Hard-coded paths are used for convenience – edit them if necessary.
    """

    input_csv = 'train_external.csv'          # raw external file
    output_csv = 'external_expanded.csv'        # processed output

    df_meta = pd.read_csv(input_csv)

    # ----------------------------------------------------------------------
    # 1. Map `classification` → binary `cancer` column
    # ----------------------------------------------------------------------
    if 'classification' not in df_meta.columns:
        raise ValueError("External CSV must contain a 'classification' column")

    class_map = {'Malignant': 1, 'Benign': 0}
    df_meta['cancer'] = df_meta['classification'].replace(class_map)

    missing_unmapped = bool(df_meta['cancer'].isna().any())
    if missing_unmapped:
        unknown_vals = df_meta.loc[df_meta['cancer'].isna(), 'classification'].unique()
        raise ValueError(f"Unrecognised classification values: {unknown_vals}")

    # Optionally drop the original column
    df_meta = df_meta.drop(columns=['classification'])

    # ----------------------------------------------------------------------
    # 1.b Expand rows -> one per .npy file
    # ----------------------------------------------------------------------

    data_root = 'processed_external_data'  # folder containing patient subfolders

    expanded_rows = []
    # Drop duplicate patient IDs to ensure each patient is processed once
    df_meta_unique = df_meta.drop_duplicates(subset='ID1')

    for _, meta_row in df_meta_unique.iterrows():
        patient_id = meta_row['ID1']
        patient_folder = os.path.join(data_root, str(patient_id))
        if not os.path.isdir(patient_folder):
            print(f"[WARN] Folder not found for patient {patient_id}: {patient_folder}")
            continue

        for npy_path in Path(patient_folder).glob('*.npy'):
            row_dict = meta_row.to_dict()
            row_dict['patient_id'] = patient_id
            row_dict['image_id'] = npy_path.stem  # e.g. '1-1'
            expanded_rows.append(row_dict)

    if not expanded_rows:
        raise RuntimeError("No .npy files found while expanding external dataset. Check data_root path.")

    df = pd.DataFrame(expanded_rows)

    # Remove the original ID1 column (redundant with patient_id)
    df = df.drop(columns=['ID1'])

    # ----------------------------------------------------------------------
    # 2. Generic boolean / numeric cleaning (similar to main dataset)
    # ----------------------------------------------------------------------

    df = df.replace({'False': 0, 'True': 1})

    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # If the external dataset contains these columns, cast to int
    for col in ['implant', 'difficult_negative_case']:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Fill missing ages (if present)
    if 'age' in df.columns:
        num_missing = df['age'].isna().sum()
        if num_missing > 0:
            mean_val = df['age'].mean()
            df['age'] = df['age'].fillna(mean_val)
            print(f"[External] Filled {num_missing} missing values in 'age' with mean: {mean_val:.2f}")

    # One-hot encode categorical columns when they exist
    categorical_cols = ['site_id', 'laterality', 'view', 'machine_id']
    present_cats = [c for c in categorical_cols if c in df.columns]
    if present_cats:
        df = pd.get_dummies(df, columns=present_cats,
                             prefix=[f"{col}_id" if col == 'site_id' else col for col in present_cats])

    # Ensure bools are ints after one-hot
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Normalise age (matching main dataset)
    if 'age' in df.columns:
        df['age'] = (df['age'] - df['age'].mean()) / df['age'].std()

    # Save
    df.to_csv(output_csv, index=False)
    print(f"[External] Preprocessed data saved to {output_csv}")


###############################################################################
# 3. MAIN ENTRY POINT – CALL WHATEVER YOU NEED
###############################################################################


if __name__ == '__main__':
    # Uncomment whichever preprocessing you want to run ↓↓↓

    # preprocess_main_dataset()
    preprocess_external_dataset()

    # For example, if you only want the main dataset, simply comment out the
    # external call:
    # preprocess_main_dataset()
    # # preprocess_external_dataset()