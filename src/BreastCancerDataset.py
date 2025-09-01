import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
import numpy as np
import os
import albumentations as A
import warnings
from pandas.errors import DtypeWarning

# Suppress mixed-type Dtype warnings that arise when Pandas encounters
# columns with heterogeneous data types (e.g., numeric values mixed with
# empty strings). These warnings can safely be ignored for this
# application because we explicitly cast the fields we care about.
warnings.filterwarnings("ignore", category=DtypeWarning)

class BreastCancerDataset(Dataset):
    """Dataset class for breast cancer detection from mammogram scans."""
    
    def __init__(self, 
                 csv_path: str, 
                 data_root: str, 
                 transform: Optional[A.Compose] = None,
                 target_col: str = 'cancer',
                 include_metadata: bool = True,
                 data_root_external: Optional[str] = None):
        """
        Initialize the dataset.
        
        Args:
            csv_path: Path to CSV file with scan_id, patient_id, and target
            data_root: Root directory containing patient folders with .npy files
            transform: Albumentations transform pipeline
            target_col: Name of target column in CSV
        """
        # Read CSV with explicit dtypes for key identifier columns to avoid
        # mixed-type warnings. `low_memory=False` ensures pandas processes the
        # file in a single pass, further reducing the chance of dtype issues.
        self.df = pd.read_csv(
            csv_path,
            dtype={
                'patient_id': str,
                'image_id': str
            },
            low_memory=False
        )
        self.data_root_main = data_root
        self.data_root_external = data_root_external if data_root_external else data_root
        self.transform = transform
        self.target_col = target_col
        self.include_metadata = include_metadata
        
        # Validate data paths
        self._validate_data_paths()
        
    def _validate_data_paths(self):
        """Validate that data files exist."""
        missing_files = []
        for idx, row in self.df.iterrows():
            file_path = self._get_file_path(str(row['patient_id']), str(row['image_id']))
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        if missing_files:
            print(f"Warning: {len(missing_files)} missing files found")
            if len(missing_files) <= 5:
                print("Missing files:", missing_files)
    
    def _get_file_path(self, patient_id: str, scan_id: str) -> str:
        """Get full file path for a scan."""
        # Check if this is DDM/CESM data based on naming pattern
        is_ddm_data = self._is_ddm_data(patient_id, scan_id)
        
        if is_ddm_data:
            # DDM data: files are directly in the folder with image_id as filename
            # Use external root if different from main root, otherwise use main root
            if self.data_root_external != self.data_root_main:
                return os.path.join(self.data_root_external, f"{scan_id}.npy")
            else:
                return os.path.join(self.data_root_main, f"{scan_id}.npy")
        else:
            # RSNA main data: nested structure patient_id/image_id.npy
            return os.path.join(self.data_root_main, str(patient_id), f"{scan_id}.npy")
    
    def _is_ddm_data(self, patient_id: str, scan_id: str) -> bool:
        """Check if this is DDM/CESM data based on naming pattern."""
        # DDM data has image_ids like 'P1_L_DM_MLO', 'P2_R_DM_CC', etc.
        scan_id_str = str(scan_id)
        return ('_DM_' in scan_id_str and scan_id_str.startswith('P')) #or str(patient_id).startswith('D')
    
    # Keep the old method name for backward compatibility
    def _is_external_data(self, patient_id: str, scan_id: str) -> bool:
        """Deprecated: Use _is_ddm_data instead."""
        return self._is_ddm_data(patient_id, scan_id)
    
    def __len__(self) -> int:
        return len(self.df)
    
    # get metadata for the corresponding idx
    def _get_metadata(self, row):
        exclude_cols = ['patient_id', 'image_id', 'cancer', 'biopsy', 'invasive', 'difficult_negative_case', 'BIRADS', 'density']       # they also excluded implant
        row = row.drop(exclude_cols, errors='ignore').astype(float)
        return torch.tensor(row.values, dtype=torch.float32)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor]:
        """
        Get a single item from the dataset.
        
        Returns:
            image: Preprocessed image tensor
            target: Target class (0 or 1)
            metadata: Dictionary with scan_id, patient_id
        """
        row = self.df.iloc[idx]
        scan_id = row['image_id']
        patient_id = row['patient_id']
        target = int(row[self.target_col])
        
        # Load image
        file_path = self._get_file_path(patient_id, scan_id)
        try:
            image = np.load(file_path)

            # Ensure float32
            if image.dtype != np.float32:
                image = image.astype(np.float32)

            # Ensure [H, W, 3] before Albumentations (if using ImageNet transforms)
            if image.ndim == 2:
                image = np.expand_dims(image, axis=-1)  # [H, W, 1]
            if image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)     # [H, W, 3]

            if self.transform:
                transformed = self.transform(image=image)
                image = transformed['image']  # [3, H, W] tensor

            else:
                image = torch.from_numpy(image).permute(2, 0, 1).float()  # [3, H, W]

                
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return dummy data
            image = torch.zeros(3, 224, 224)
            target = 0
        
        # needed to modify for patching
        if self.include_metadata:
            metadata = self._get_metadata(self.df.loc[idx])
        else:
            metadata = torch.zeros(1)  # placeholder; indicates no metadata/patching
        # metadata = {
        #     'scan_id': scan_id,
        #     'patient_id': patient_id,
        #     'file_path': file_path
        # }
        
        return image, target, metadata