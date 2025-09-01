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

    input_csv = 'train_undersampling.csv'
    output_csv = 'train_undersampling_expanded.csv'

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
    """Preprocess an *external* dataset with specific column mappings.

    Expected CSV structure:
        Image_name, Patient_ID, Side, Age, View, Pathology Classification/ Follow up, ...

    Column mappings:
        Image_name -> image_id
        Patient_ID -> patient_id  
        Side (L or R) -> laterality_L or laterality_R (binary values)
        Age -> age (standardized)
        View -> view_MLO, view_CC, etc. (one-hot encoded)
        Pathology Classification/ Follow up -> cancer (Malignant=1, Benign=0, Normal=0)
    """

    input_csv = 'DM.csv'                    # raw external file
    output_csv = 'DM_expanded.csv'    # processed output

    df = pd.read_csv(input_csv)
    
    # Strip whitespace from column names and values
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()

    # ----------------------------------------------------------------------
    # 1. Column mapping and renaming
    # ----------------------------------------------------------------------
    
    # Rename columns according to mapping
    column_mapping = {
        'Image_name': 'image_id',
        'Patient_ID': 'patient_id'
    }
    df = df.rename(columns=column_mapping)

    # ----------------------------------------------------------------------
    # 2. Map `Pathology Classification/ Follow up` → binary `cancer` column
    # ----------------------------------------------------------------------
    pathology_col = 'Pathology Classification/ Follow up'
    if pathology_col not in df.columns:
        raise ValueError(f"External CSV must contain a '{pathology_col}' column")

    class_map = {'Malignant': 1, 'Benign': 0, 'Normal': 0}
    df['cancer'] = df[pathology_col].replace(class_map)

    missing_unmapped = bool(df['cancer'].isna().any())
    if missing_unmapped:
        unknown_vals = df.loc[df['cancer'].isna(), pathology_col].unique()
        raise ValueError(f"Unrecognised pathology classification values: {unknown_vals}")

    # Drop the original column
    df = df.drop(columns=[pathology_col])

    # ----------------------------------------------------------------------
    # 3. Process Side column -> laterality_L and laterality_R
    # ----------------------------------------------------------------------
    if 'Side' in df.columns:
        # Create binary laterality columns
        df['laterality_L'] = (df['Side'] == 'L').astype(int)
        df['laterality_R'] = (df['Side'] == 'R').astype(int)
        # Drop original Side column
        df = df.drop(columns=['Side'])
    else:
        print("[WARN] No 'Side' column found in external dataset")

    # ----------------------------------------------------------------------
    # 4. Process Age column
    # ----------------------------------------------------------------------
    if 'Age' in df.columns:
        # Convert Age to numeric, handle any missing values
        df['age'] = pd.to_numeric(df['Age'], errors='coerce')
        num_missing = df['age'].isna().sum()
        if num_missing > 0:
            mean_val = df['age'].mean()
            df['age'] = df['age'].fillna(mean_val)
            print(f"[External] Filled {num_missing} missing values in 'age' with mean: {mean_val:.2f}")
        
        # Standardize age (z-score normalization)
        df['age'] = (df['age'] - df['age'].mean()) / df['age'].std()
        
        # Drop original Age column
        df = df.drop(columns=['Age'])
    else:
        print("[WARN] No 'Age' column found in external dataset")

    # ----------------------------------------------------------------------
    # 5. One-hot encode View column -> view_MLO, view_CC, etc.
    # ----------------------------------------------------------------------
    if 'View' in df.columns:
        # One-hot encode the View column
        df = pd.get_dummies(df, columns=['View'], prefix='view')
    else:
        print("[WARN] No 'View' column found in external dataset")

    # ----------------------------------------------------------------------
    # 6. Generic boolean / numeric cleaning (similar to main dataset)
    # ----------------------------------------------------------------------

    df = df.replace({'False': 0, 'True': 1})

    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # If the external dataset contains these columns, cast to int
    for col in ['implant', 'difficult_negative_case']:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # One-hot encode any additional categorical columns when they exist
    additional_categorical_cols = ['site_id', 'machine_id']
    present_cats = [c for c in additional_categorical_cols if c in df.columns]
    if present_cats:
        df = pd.get_dummies(df, columns=present_cats,
                             prefix=[f"{col}_id" if col == 'site_id' else col for col in present_cats])

    # Ensure bools are ints after one-hot
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # ----------------------------------------------------------------------
    # 7. Remove unnecessary columns
    # ----------------------------------------------------------------------
    columns_to_remove = [
        'Breast density (ACR)',
        'BIRADS', 
        'Findings',
        'Tags',
        'Machine',
        'age'
    ]
    
    # Only drop columns that actually exist in the dataframe
    existing_cols_to_remove = [col for col in columns_to_remove if col in df.columns]
    if existing_cols_to_remove:
        df = df.drop(columns=existing_cols_to_remove)
        print(f"[External] Removed unnecessary columns: {existing_cols_to_remove}")

    # Save
    df.to_csv(output_csv, index=False)
    print(f"[External] Preprocessed data saved to {output_csv}")
    print(f"[External] Final dataset shape: {df.shape}")
    print(f"[External] Columns: {list(df.columns)}")


###############################################################################
# 3. MAIN ENTRY POINT – CALL WHATEVER YOU NEED
###############################################################################


if __name__ == '__main__':
    # Uncomment whichever preprocessing you want to run ↓↓↓

    preprocess_main_dataset()
    # preprocess_external_dataset()

    # For example, if you only want the main dataset, simply comment out the
    # external call:
    # preprocess_main_dataset()
    # # preprocess_external_dataset()