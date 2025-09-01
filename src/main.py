# from DataPreprocessor import DataPreprocessor

# # Initialize preprocessor
# preprocessor = DataPreprocessor(
#     # data_path="../data/input_dcms",
#     # data_path="../data/cancer",
#     # data_path="../data",
#     data_path = "../../RSNABreastCancerDetection/data/rsna-breast-cancer-detection/train_images",
    # output_path="../processed_data", 
#     output_path="../../processed_data", 
    # resize_to=(512, 512),
#     crop=True,
#     apply_voilut=True,
#     stretch=True
# )

# # Get dataset info
# stats = preprocessor.get_statistics()
# print(stats)

# # Process all files
# preprocessor.process_dcm()

#=============================================================================

from BreastCancerTrainer import BreastCancerTrainer
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    """Main function to run training."""
    
    config = {
        'model_name': 'efficientnet_b0',
        'num_classes': 1,
        'default_metric': 'pF1',        # Good for imbalanced data
        'pretrained': True,              # Essential for transfer learning
        'patched': False,
        'class_weight': True,            # ✅ ENABLE - helps with 23.16% positive rate
        'soft_label': False,
        'soft_pos': 0.9,
        'soft_neg': 0.0,
        'threshold': 0.35,                # ✅ LOWER threshold - 23% positive rate needs lower threshold
        'focal_loss': True,              # ✅ ENABLE focal loss - good for moderate imbalance
        'batch_size': 32,                # ✅ GOOD batch size for 5000 samples
        'learning_rate': 1e-4,           # ✅ GOOD learning rate
        'weight_decay': 1e-4,
        'warmup_start_lr_factor': 0.01,
        'epochs': 80,                    # ✅ REDUCE epochs - more data means faster convergence
        'warmup_epochs': 3,              # ✅ ENABLE warmup - helps with larger batch size
        'patience': 30,                  # ✅ REDUCE patience - more data available
        'num_workers': 5,
        'k_folds': 5,                    # ✅ GOOD for 5000 samples
        'target_col': 'cancer',
        'output_dir': 'outputs/main_undersampling',
        'use_external_data': False, 
        'external_data_ratio': 0
    }

    # if config['use_external_data']:
    #     config['external_csv_path'] = 'DM_expanded.csv'
    

    csv_path = 'train_undersampling_expanded.csv'      # path for training
    data_root = 'processed_data'  # Point to external .npy files
    data_root_external = None  
    
#     # Create trainer
    trainer = BreastCancerTrainer(config)
    
#     # Run K-fold cross validation
    fold_results = trainer.train_with_kfold(csv_path, data_root, data_root_external, k_folds=config["k_folds"], resume=False)
    
#     print("DDM training completed successfully!")
    
#     # Fine-tune on main RSNA dataset
#     print("\nStarting fine-tuning on main RSNA dataset...")
#     main_csv_path = 'train_expanded.csv'  # Main dataset CSV (cleaned column names)
#     main_data_root = 'processed_data'     # Main dataset .npy files
#     ddm_output_dir = config['output_dir']  # Where DDM models were saved
    
#     finetune_results = trainer.fine_tune_on_main_dataset(
#         main_csv_path=main_csv_path,
#         main_data_root=main_data_root, 
#         ddm_output_dir=ddm_output_dir,
#         k_folds=config["k_folds"]
#     )
    
#     print("Fine-tuning completed successfully!")
#     print("\n🎉 COMPLETE PIPELINE FINISHED! 🎉")
#     print("=" * 50)
#     print("✅ Step 1: DDM-CESM training completed")
#     print("✅ Step 2: Fine-tuning on main RSNA dataset completed") 
#     print("📊 Check output directories for detailed results and models")
#     print("📈 Final test evaluation performed on main dataset")

    #  to test the final_test_evaluation

    # Load data
    # df = pd.read_csv(csv_path)
    
    # # Split into train/test first
    # train_df, test_df = train_test_split(
    #     df, 
    #     test_size=0.1, 
    #     stratify=df['cancer'],
    #     random_state=42
    # )

    # # Final evaluation on test set
    # trainer._final_test_evaluation(test_df, data_root, 0.3)



if __name__ == "__main__":
    # Register the global exception handler
    sys.excepthook = BreastCancerTrainer.handle_exception
    main()