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

# import pandas as pd
# from sklearn.model_selection import train_test_split

def main():
    """Main function to run training."""
    # Configuration for DDM-CESM ONLY training (1003 samples, 33% positive rate)
    config = {
        'model_name': 'efficientnet_b0',  # Good choice for small dataset
        'num_classes': 1,
        'default_metric': 'pF1',     # Good for imbalanced data
        'pretrained': True,          # Essential for small dataset
        'patched': False,
        'class_weight': False,       # Using focal loss instead
        'soft_label': False,         # Using focal loss instead
        'soft_pos': 0.9,            
        'soft_neg': 0.0,            
        'threshold': 0.3,            # Start with 0.3, will be tuned automatically
        'focal_loss': True,          # Excellent for 33% positive rate
        'batch_size': 16,            # Smaller batch for small dataset
        'learning_rate': 5e-5,       # Conservative for small dataset
        'weight_decay': 1e-4,        
        'warmup_start_lr_factor': 0.01,
        'epochs': 150,               # More epochs for small dataset
        'warmup_epochs': 0,          # No warmup for small batch
        'patience': 30,              # Increased patience
        'num_workers': 6,            
        'k_folds': 4,                # Reduced to 4 for more training data per fold
        'target_col': 'cancer',
        'output_dir': 'outputs/DDM_CESM_only',
        'use_external_data': False,  # NOT using external - we ARE the external dataset
        'external_data_ratio': 0     # Not used
    }

    if config['use_external_data']:
        config['external_csv_path'] = 'DM_expanded.csv'
    
    # Paths for DDM-CESM ONLY training
    csv_path = 'DM_expanded.csv'      # Use the external dataset as main dataset
    data_root = 'processed_CESM-external'  # Point to external .npy files (flat structure)
    data_root_external = None         # Not used for DDM-CESM only training
    
    # Create trainer
    trainer = BreastCancerTrainer(config)
    
    # Run K-fold cross validation on DDM dataset
    fold_results = trainer.train_with_kfold(csv_path, data_root, data_root_external, k_folds=config["k_folds"], resume=False)
    
    print("DDM training completed successfully!")
    
    # Fine-tune on main RSNA dataset
    print("\nStarting fine-tuning on main RSNA dataset...")
    main_csv_path = 'train_expanded.csv'  # Main dataset CSV (cleaned column names)
    main_data_root = 'processed_data'     # Main dataset .npy files
    ddm_output_dir = config['output_dir']  # Where DDM models were saved
    
    finetune_results = trainer.fine_tune_on_main_dataset(
        main_csv_path=main_csv_path,
        main_data_root=main_data_root, 
        ddm_output_dir=ddm_output_dir,
        k_folds=config["k_folds"]
    )
    
    print("Fine-tuning completed successfully!")
    print("\n🎉 COMPLETE PIPELINE FINISHED! 🎉")
    print("=" * 50)
    print("✅ Step 1: DDM-CESM training completed")
    print("✅ Step 2: Fine-tuning on main RSNA dataset completed") 
    print("📊 Check output directories for detailed results and models")
    print("📈 Final test evaluation performed on main dataset")

    """ to test the final_test_evaluation

    # Load data
    # df = pd.read_csv(csv_path)
    
    # # Split into train/test first
    # train_df, test_df = train_test_split(
    #     df, 
    #     test_size=0.05, 
    #     stratify=df['cancer'],
    #     random_state=42
    # )

    # # Final evaluation on test set
    # trainer._final_test_evaluation(test_df, data_root)

    """


if __name__ == "__main__":
    # Register the global exception handler
    sys.excepthook = BreastCancerTrainer.handle_exception
    main()