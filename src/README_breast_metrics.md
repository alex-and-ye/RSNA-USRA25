# Breast-Level Metrics Implementation

## Overview
The system now calculates all metrics (pF1, accuracy, precision, recall, etc.) at the **breast level** rather than individual scan level, using the **max strategy** to combine CC and MLO views.

## How It Works

### Data Structure
- **Before**: Each row in dataset = 1 mammogram scan (CC or MLO view)
- **After**: Scans are grouped by `patient_id` + `laterality` (left/right breast)

### One-Hot Encoded Columns Support
The system handles one-hot encoded view and laterality columns:

**Your Dataset Structure:**
- **View columns**: `view_AT`, `view_CC`, `view_LM`, `view_LMO`, `view__ML`, `view_MLO` (exactly one = 1 per scan)
- **Laterality columns**: `laterality_L`, `laterality_R` (exactly one = 1 per scan)

**How It's Processed:**
1. **Detection**: System finds all `view_*` and `laterality_*` columns automatically
2. **Conversion**: One-hot encoding → categorical values (e.g., `laterality_L=1` → `laterality='L'`)
3. **Grouping**: Scans grouped by `patient_id` + extracted laterality

### Max Strategy
For each breast with multiple views (e.g., CC and MLO):
1. **Probability**: `breast_prob = max(view1_probability, view2_probability, ...)`
2. **Prediction**: `breast_pred = 1 if breast_prob >= threshold else 0` 
3. **Ground Truth**: Same cancer label for all views of the same breast (validated with warnings if inconsistent)

### Example with Your Data
```
Patient A, Left Breast (laterality_L=1):
- Scan 1: view_CC=1, prob=0.3, pred=0
- Scan 2: view_MLO=1, prob=0.7, pred=1
- Result: breast_prob=max(0.3, 0.7)=0.7, breast_pred=1 (if threshold ≤ 0.7)

Patient A, Right Breast (laterality_R=1):  
- Scan 3: view_CC=1, prob=0.2, pred=0
- Scan 4: view_MLO=1, prob=0.4, pred=0  
- Result: breast_prob=max(0.2, 0.4)=0.4, breast_pred=0 (if threshold > 0.4)
```

## Supported View Types
The system automatically detects and handles any view types in your dataset:
- `view_AT` (AT view)
- `view_CC` (Craniocaudal)  
- `view_LM` (Lateral Medial)
- `view_LMO` (Lateral Mediolateral Oblique)
- `view__ML` (Mediolateral)
- `view_MLO` (Mediolateral Oblique)

## Configuration

Add to your config dictionary:
```python
config = {
    # ... existing config ...
    'breast_threshold': 0.5,  # Threshold for breast-level predictions
                             # Falls back to 'threshold' if not specified
}
```

## Code Changes

### Modified Functions
- `train_epoch()`: Now calculates breast-level metrics
- `validate_epoch()`: Now calculates breast-level metrics  
- `_final_test_evaluation()`: Ensemble test uses breast-level metrics

### New Function
- `group_predictions_by_breast()`: Groups scan predictions into breast predictions
  - Automatically detects one-hot encoded columns
  - Converts to categorical for grouping
  - Applies max strategy within each breast

## Debugging & Logging

The system provides detailed logging:
```
INFO - Grouped 1000 scans into 500 breasts
INFO - Available views: ['AT', 'CC', 'LM', 'LMO', 'ML', 'MLO']  
INFO - Available lateralities: ['L', 'R']
DEBUG - View distribution: {'CC': 400, 'MLO': 350, 'AT': 150, 'LM': 100}
DEBUG - Patient 123 L breast has 2 views: ['CC', 'MLO'], max_prob=0.756
```

## Clinical Rationale

The **max strategy** is conservative and clinically appropriate:
- ✅ **If any view shows cancer signs → flag the breast**
- ✅ **Handles multiple view types** (CC, MLO, AT, LM, etc.)
- ✅ **Handles poor quality views** (good view can still detect cancer)
- ✅ **Reduces false negatives** (better to investigate than miss)
- ✅ **Matches clinical workflow** (radiologists examine all views together)

## Backwards Compatibility

- All existing code works unchanged
- Configuration options remain the same
- Only the metrics calculation level changes (breast vs scan)
- CSV outputs and logging format remain consistent
- Automatically handles both categorical and one-hot encoded columns

## Expected Changes

- **Higher sensitivity** (recall) due to max strategy
- **Slightly lower precision** (more conservative predictions)
- **Fewer total samples** (N breasts < N scans)
- **More clinically relevant metrics**
- **Robust handling** of different view combinations per breast