# Example: How Breast-Level Metrics Work with One-Hot Encoded Data

import pandas as pd
import numpy as np

# Example of your dataset structure
def create_example_dataset():
    """Create example dataset with one-hot encoded view and laterality columns."""
    
    # Example rows - each represents one mammogram scan
    data = [
        # Patient 1, Left breast, CC and MLO views
        {'patient_id': '001', 'image_id': 'scan_1', 'cancer': 1,
         'view_AT': 0, 'view_CC': 1, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 0,
         'laterality_L': 1, 'laterality_R': 0},
        {'patient_id': '001', 'image_id': 'scan_2', 'cancer': 1,
         'view_AT': 0, 'view_CC': 0, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 1,
         'laterality_L': 1, 'laterality_R': 0},
        
        # Patient 1, Right breast, CC and MLO views  
        {'patient_id': '001', 'image_id': 'scan_3', 'cancer': 0,
         'view_AT': 0, 'view_CC': 1, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 0,
         'laterality_L': 0, 'laterality_R': 1},
        {'patient_id': '001', 'image_id': 'scan_4', 'cancer': 0,
         'view_AT': 0, 'view_CC': 0, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 1,
         'laterality_L': 0, 'laterality_R': 1},
        
        # Patient 2, Left breast, only CC view available
        {'patient_id': '002', 'image_id': 'scan_5', 'cancer': 1,
         'view_AT': 0, 'view_CC': 1, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 0,
         'laterality_L': 1, 'laterality_R': 0},
         
        # Patient 2, Right breast, AT and LM views
        {'patient_id': '002', 'image_id': 'scan_6', 'cancer': 0,
         'view_AT': 1, 'view_CC': 0, 'view_LM': 0, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 0,
         'laterality_L': 0, 'laterality_R': 1},
        {'patient_id': '002', 'image_id': 'scan_7', 'cancer': 0,
         'view_AT': 0, 'view_CC': 0, 'view_LM': 1, 'view_LMO': 0, 'view__ML': 0, 'view_MLO': 0,
         'laterality_L': 0, 'laterality_R': 1},
    ]
    
    return pd.DataFrame(data)

def demonstrate_breast_grouping():
    """Demonstrate how scans are grouped into breasts using max strategy."""
    
    df = create_example_dataset()
    print("=== ORIGINAL SCAN-LEVEL DATA ===")
    print(df[['patient_id', 'image_id', 'cancer', 'view_CC', 'view_MLO', 'view_AT', 'view_LM', 'laterality_L', 'laterality_R']])
    print()
    
    # Simulate model predictions (probabilities) for each scan
    scan_probabilities = [0.85, 0.72, 0.15, 0.28, 0.91, 0.05, 0.12]  # 7 scans
    scan_predictions = [1 if p >= 0.5 else 0 for p in scan_probabilities]
    
    print("=== SCAN-LEVEL PREDICTIONS ===")
    results_df = df.copy()
    results_df['probability'] = scan_probabilities
    results_df['prediction'] = scan_predictions
    print(results_df[['patient_id', 'image_id', 'cancer', 'probability', 'prediction', 'laterality_L', 'laterality_R']])
    print()
    
    # Convert one-hot to categorical (what the system does internally)
    def get_view(row):
        view_cols = ['view_AT', 'view_CC', 'view_LM', 'view_LMO', 'view__ML', 'view_MLO']
        for col in view_cols:
            if row[col] == 1:
                return col.replace('view_', '')
        return 'unknown'
    
    def get_laterality(row):
        if row['laterality_L'] == 1:
            return 'L'
        elif row['laterality_R'] == 1:
            return 'R'
        return 'unknown'
    
    results_df['view'] = results_df.apply(get_view, axis=1)
    results_df['laterality'] = results_df.apply(get_laterality, axis=1)
    
    print("=== CONVERTED TO CATEGORICAL (INTERNAL) ===")
    print(results_df[['patient_id', 'image_id', 'view', 'laterality', 'probability', 'prediction', 'cancer']])
    print()
    
    # Group by breast and apply max strategy
    print("=== BREAST-LEVEL GROUPING (MAX STRATEGY) ===")
    breast_groups = results_df.groupby(['patient_id', 'laterality'])
    
    for (patient_id, laterality), group in breast_groups:
        views = group['view'].tolist()
        probs = group['probability'].tolist()
        preds = group['prediction'].tolist()
        labels = group['cancer'].tolist()
        
        # Max strategy
        breast_prob = max(probs)
        breast_pred = 1 if breast_prob >= 0.5 else 0
        breast_target = labels[0]  # Should be same for all views
        
        print(f"Patient {patient_id}, {laterality} breast:")
        print(f"  Views: {views}")
        print(f"  Scan probabilities: {probs}")
        print(f"  Scan predictions: {preds}")
        print(f"  → Breast probability: {breast_prob:.3f} (max)")
        print(f"  → Breast prediction: {breast_pred}")
        print(f"  → Ground truth: {breast_target}")
        print()
    
    print("=== FINAL BREAST-LEVEL METRICS INPUT ===")
    print("Instead of 7 scan predictions, we now have 4 breast predictions:")
    print("Patient 001-L: pred=1, prob=0.850, target=1")
    print("Patient 001-R: pred=0, prob=0.280, target=0") 
    print("Patient 002-L: pred=1, prob=0.910, target=1")
    print("Patient 002-R: pred=0, prob=0.120, target=0")
    print()
    print("pF1, accuracy, recall, precision calculated on these 4 breast-level predictions!")

if __name__ == "__main__":
    demonstrate_breast_grouping() 