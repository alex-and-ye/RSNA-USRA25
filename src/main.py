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
import argparse

def main():
    """Main function to run training."""
    parser = argparse.ArgumentParser(
        description="Train the BreastCancer model with configurable hyperparameters and paths."
    )

    # Model and training hyperparameters
    parser.add_argument('--model_name', default='efficientnet_b0', help="Model:'vit' or 'efficientnet_b0' or 'resnet50' or 'densenet121' or 'convnext_tiny'")
    parser.add_argument('--num_classes', type=int, default=1, help='Number of output classes')
    parser.add_argument('--default_metric', default='balanced_accuracy', help="'balanced_accuracy' (original) or 'pF1' or 'macroF1' or 'recall' or 'precision'")
    parser.add_argument('--pretrained', type=lambda x: str(x).lower() in ['true', '1', 'yes'], default=True,
                        help='Use pretrained weights (true/false)')
    parser.add_argument('--patched', type=lambda x: str(x).lower() in ['true', '1', 'yes'], default=True,
                        help='Train on patch-based dataset (true/false)')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--learning_rate', type=float, default=1.6e-3)
    parser.add_argument('--weight_decay', type=float, default=1.6e-3)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=40,
                        help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--k_folds', type=int, default=5)
    parser.add_argument('--target_col', default='cancer')
    parser.add_argument('--output_dir', default='outputs/test_run_smooth_label')

    # NEW soft label hyperparameters
    parser.add_argument('--soft_label', type=lambda x: str(x).lower() in ['true', '1', 'yes'], default=False,
                        help='Use soft labels (true/false). If true, set num_classes = 1; otherwise, set num_classes = 2')
    parser.add_argument('--soft_pos', type=float, default=0.9, help='Positive class value for soft labels')
    parser.add_argument('--soft_neg', type=float, default=0.0, help='Negative class value for soft labels')
    parser.add_argument('--threshold', type=float, default=0.5, help='Prediction threshold when using soft labels')

    # Data paths
    parser.add_argument('--csv_path', default='train_expanded.csv', help='Path to CSV with metadata')
    parser.add_argument('--data_root', default='processed_data', help='Root directory with processed data')

    args = parser.parse_args()

    # Configuration dictionary expected by BreastCancerTrainer
    config = {
        'model_name': args.model_name,
        'num_classes': args.num_classes,
        'default_metric': args.default_metric,
        'pretrained': args.pretrained,
        'patched': args.patched,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'epochs': args.epochs,
        'patience': args.patience,
        'num_workers': args.num_workers,
        'k_folds': args.k_folds,
        'target_col': args.target_col,
        'output_dir': args.output_dir,
        'soft_label': args.soft_label,
        'soft_pos': args.soft_pos,
        'soft_neg': args.soft_neg,
        'threshold': args.threshold,
    }

    csv_path = args.csv_path
    data_root = args.data_root
    
    # Create trainer
    trainer = BreastCancerTrainer(config)
    
    # Run K-fold cross validation
    fold_results = trainer.train_with_kfold(csv_path, data_root, k_folds=args.k_folds)
    
    print("Training completed successfully!")


if __name__ == "__main__":
    # Register the global exception handler
    sys.excepthook = BreastCancerTrainer.handle_exception
    main()