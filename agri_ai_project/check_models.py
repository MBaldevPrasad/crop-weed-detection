"""
Check Model File Integrity
===========================
This script checks if your model files can be loaded properly.
If not, it suggests retraining.
"""

import os
import pickle

def check_model_file(model_path):
    """Check if a pickle file can be loaded"""
    print(f"\nChecking: {model_path}")
    print("-" * 60)
    
    if not os.path.exists(model_path):
        print("❌ File does not exist!")
        return False
    
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"File size: {file_size:.2f} MB")
    
    # Try loading with different methods
    success = False
    
    methods = [
        ("Default", {}),
        ("Latin1", {"encoding": "latin1"}),
        ("Bytes", {"encoding": "bytes"}),
        ("Fix imports", {"fix_imports": True, "encoding": "bytes"}),
    ]
    
    for method_name, kwargs in methods:
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f, **kwargs)
            print(f"✅ SUCCESS with method: {method_name}")
            
            # Check structure
            if isinstance(model_data, dict):
                print(f"   Model format: Dictionary")
                print(f"   Keys: {list(model_data.keys())}")
                if 'class_names' in model_data:
                    print(f"   Classes: {model_data['class_names']}")
            else:
                print(f"   Model format: Direct object")
            
            success = True
            break
        except Exception as e:
            print(f"❌ Failed with {method_name}: {type(e).__name__}")
    
    return success

def main():
    print("="*60)
    print("MODEL FILE INTEGRITY CHECK")
    print("="*60)
    
    models_dir = 'weed_app/models'
    
    model_files = [
        'rf_model.pkl',
        'svm_model.pkl', 
        'ann_model.pkl',
        'deep_rf.pkl'
    ]
    
    results = {}
    
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        results[model_file] = check_model_file(model_path)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for model_file, success in results.items():
        status = "✅ OK" if success else "❌ CORRUPTED"
        print(f"{model_file}: {status}")
    
    # Recommendation
    if not all(results.values()):
        print("\n⚠️  RECOMMENDATION:")
        print("Some model files are corrupted or incompatible.")
        print("\nTo fix this, run:")
        print("  python train_all_models.py")
        print("\nThis will retrain all models with proper encoding.")
    else:
        print("\n✅ All models loaded successfully!")
        print("Your models are ready to use.")

if __name__ == '__main__':
    main()
