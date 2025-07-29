# Example usage for DataPreprocessor - PNG and JPG support
from DataPreprocessor import DataPreprocessor

# # Initialize preprocessor for PNG images
# png_preprocessor = DataPreprocessor(
#     data_path="../data/png_images",  # Path to PNG images
#     output_path="../processed_png_data", 
#     resize_to=(512, 512),
#     crop=True,
#     apply_voilut=True,
#     stretch=True
# )

# # Get PNG dataset info
# png_stats = png_preprocessor.get_statistics("png")
# print("PNG Stats:", png_stats)

# # Process PNG files
# png_preprocessor.process_png_images()  # or png_preprocessor.process_images("png")

#=============================================================================

# Initialize preprocessor for JPG images
jpg_preprocessor = DataPreprocessor(
    data_path="CESM-external",  # Path to JPG images (all on same level)
    output_path="processed_CESM-external", 
    resize_to=(512, 512),
    crop=True,
    apply_voilut=True,  # No effect for JPG, kept for compatibility
    stretch=True
)

# Get JPG dataset info
jpg_stats = jpg_preprocessor.get_statistics("jpg")
print("JPG Stats:", jpg_stats)

# Process JPG files
jpg_preprocessor.process_jpg_images()  # or jpg_preprocessor.process_images("jpg")

# #=============================================================================

# from BreastCancerTrainer import BreastCancerTrainer
# import sys

# # import pandas as pd
# # from sklearn.model_selection import train_test_split

# def main():
#     """Main function to run training."""
#     # Configuration
#     config = {
#         'model_name': 'densenet121',  # or 'vit'  # or 'efficientnet_b0' or 'resnet50' or 'densenet121' or 'convnext_tiny'
#         'num_classes': 1,
#         'default_metric': 'pF1', # ['balanced_accuracy', 'pF1'],# 'balanced_accuracy' (original) or 'pF1' or 'macroF1' or 'recall' or 'precision'
#         'pretrained': True,
#         'patched': False,
#         'class_weight': False,       # if want to add more weight to positive class (will significantly increase recall and decrease precision)
#         'soft_label': False,         # will use BCE loss, and sigmoid. MUST SET num_classes = 1. If set false, MUST SET num_classes = 2
#         'soft_pos': 0.9,            # for soft_label. Ignore if not use soft_label
#         'soft_neg': 0.0,            # for soft_label. Ignore if not use soft_label
#         'threshold': 0.3424,           # for soft_label and focal_loss. Ignore if not use soft_label. To increase Precision, Raise the threshold. To increase Recall, Lower the threshold
#         'focal_loss': True,         # if True must set soft_label False and num_classes = 1
#         'batch_size': 128,          # can be 1024 for H100
#         'learning_rate': 4e-4,              # set to 1e-4 for small batch_size (linear relationship with batch size)
#         'weight_decay': 4e-4,               # # set to 1e-4 for small batch_size
#         'warmup_start_lr_factor': 0.01,         # Start at 1% of target LR
#         'epochs': 60,
#         'warmup_epochs': 5,                     # set to 0 for small batch_size (32)
#         'patience': 55,
#         'num_workers': 16,           # --cpus-per-task  
#         'k_folds': 5,
#         'target_col': 'cancer',
#         'output_dir': 'outputs/densenet121_WithCustomWeights',
#         'use_external_data': False,
#         'external_data_ratio': 0.2,
#         # ===== NEW: BREAST-LEVEL METRICS CONFIGURATION =====
#         'breast_threshold': 0.3424,  # Threshold for breast-level predictions (uses max probability from CC+MLO views)
#                                      # If not specified, will use 'threshold' value as fallback
#         # Note: All metrics (pF1, accuracy, etc.) are now calculated per breast using max strategy:
#         # - Each breast's prediction = max(CC_probability, MLO_probability) 
#         # - Each breast's ground truth = same for both CC and MLO views
#         # - Metrics computed on breast-level predictions instead of individual scan predictions
#     }

#     if config['use_external_data']:
#         config['external_csv_path'] = 'external_expanded.csv'
    
#     # Paths (adjust these to your data)
#     csv_path = 'train_expanded.csv'  # Your CSV file with scan_id, patient_id, cancer columns
#     data_root = 'processed_data'      # Root directory containing patient folders with .npy files
#     data_root_external = 'processed_external_data'
    
#     # Create trainer
#     trainer = BreastCancerTrainer(config)
    
#     # Run K-fold cross validation
#     fold_results = trainer.train_with_kfold(csv_path, data_root, data_root_external, k_folds=config["k_folds"], resume=False)
    
#     print("Training completed successfully!")

#     """ to test the final_test_evaluation

#     # Load data
#     # df = pd.read_csv(csv_path)
    
#     # # Split into train/test first
#     # train_df, test_df = train_test_split(
#     #     df, 
#     #     test_size=0.05, 
#     #     stratify=df['cancer'],
#     #     random_state=42
#     # )

#     # # Final evaluation on test set
#     # trainer._final_test_evaluation(test_df, data_root)

#     """


# if __name__ == "__main__":
#     # Register the global exception handler
#     sys.excepthook = BreastCancerTrainer.handle_exception
#     main()