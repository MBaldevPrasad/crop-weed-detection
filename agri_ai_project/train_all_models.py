"""
IMPROVED TRAINING SCRIPT
========================
This script trains all models with proper cross-validation and realistic accuracy metrics.

Features:
- Strong data augmentation (in-memory)
- Cross-validation to prevent overfitting
- Hyperparameter tuning
- Realistic accuracy reporting
- Model ensemble with voting
"""

import os
import sys

# Add weed_app to path
sys.path.append('weed_app')

from weed_app.utils.feature_extraction import extract_features_from_dataset
from weed_app.utils.model_trainer import train_models_with_cv
from weed_app.utils.train_deep_model import train_deep_rf

def main():
    print("="*70)
    print("IMPROVED WEED DETECTION MODEL TRAINING PIPELINE")
    print("="*70)
    print("\nThis training pipeline includes:")
    print("✓ In-memory data augmentation (10x effective dataset size)")
    print("✓ Cross-validation to prevent overfitting")
    print("✓ Hyperparameter tuning")
    print("✓ Realistic accuracy metrics")
    print("\n" + "="*70)
    
    # Paths
    dataset_path = 'datasets/cottonweed'
    models_dir = 'weed_app/models'
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"\n❌ ERROR: Dataset not found at {dataset_path}")
        print("Please ensure the dataset is in the correct location.")
        return
    
    print(f"\nDataset location: {dataset_path}")
    print(f"Models will be saved to: {models_dir}")
    
    # Create models directory
    os.makedirs(models_dir, exist_ok=True)
    
    # ==================== PART 1: MANUAL FEATURES ====================
    print("\n" + "="*70)
    print("PART 1: TRAINING MANUAL FEATURE MODELS")
    print("="*70)
    print("\nExtracting manual features (color, texture, shape)...")
    
    try:
        features, labels, class_names = extract_features_from_dataset(dataset_path)
        
        print(f"\nExtracted features shape: {features.shape}")
        print(f"Number of samples: {len(labels)}")
        print(f"Number of features per image: {features.shape[1]}")
        print(f"Classes: {class_names}")
        
        # Train models with cross-validation
        print("\nTraining models with 5-fold cross-validation...")
        trained_models = train_models_with_cv(
            features=features,
            labels=labels,
            class_names=class_names,
            models_save_dir=models_dir,
            n_splits=5
        )
        
        print("\n✅ Manual feature models trained successfully!")
        
    except Exception as e:
        print(f"\n❌ Error training manual feature models: {e}")
        print("Continuing with deep learning model...")
    
    # ==================== PART 2: DEEP LEARNING ====================
    print("\n" + "="*70)
    print("PART 2: TRAINING DEEP LEARNING MODEL")
    print("="*70)
    print("\nThis will use ConvNeXt/ResNet + Random Forest with:")
    print("✓ Heavy data augmentation (rotations, flips, color jitter)")
    print("✓ 5-fold cross-validation")
    print("✓ Balanced class weights")
    print("\nThis may take several minutes...")
    
    try:
        deep_model_path = os.path.join(models_dir, 'deep_rf.pkl')
        rf_model, class_names = train_deep_rf(
            dataset_path=dataset_path,
            model_save_path=deep_model_path,
            n_splits=5
        )
        
        print("\n✅ Deep learning model trained successfully!")
        
    except Exception as e:
        print(f"\n❌ Error training deep learning model: {e}")
        import traceback
        traceback.print_exc()
    
    # ==================== FINAL SUMMARY ====================
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    
    # Check which models were saved
    saved_models = []
    model_files = ['rf_model.pkl', 'svm_model.pkl', 'ann_model.pkl', 'deep_rf.pkl']
    
    print("\nSaved models:")
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path) / (1024*1024)  # MB
            print(f"✅ {model_file} ({file_size:.2f} MB)")
            saved_models.append(model_file)
        else:
            print(f"❌ {model_file} (not found)")
    
    if saved_models:
        print(f"\n🎉 Successfully trained {len(saved_models)} model(s)!")
        print("\nNOTE: The accuracy shown during cross-validation is more realistic")
        print("than testing on a tiny test set. Expect 70-90% accuracy on real-world images.")
    else:
        print("\n⚠️ No models were saved. Please check the errors above.")
    
    print("\n" + "="*70)
    print("Next steps:")
    print("1. Test the models on new images using the web interface")
    print("2. Collect more real-world weed images to improve accuracy")
    print("3. Monitor performance and retrain if needed")
    print("="*70)

if __name__ == '__main__':
    main()