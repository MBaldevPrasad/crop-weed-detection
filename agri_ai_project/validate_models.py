"""
Model Validation Script
========================
Run this AFTER training to validate your models on unseen data
"""

import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import sys

sys.path.append('weed_app')

from weed_app.utils.feature_extraction import extract_features_from_dataset

def validate_models():
    """
    Validate all trained models on a held-out test set
    """
    print("="*70)
    print("MODEL VALIDATION - TESTING ON UNSEEN DATA")
    print("="*70)
    
    # Load dataset
    dataset_path = 'datasets/cottonweed'
    models_dir = 'weed_app/models'
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        return
    
    print(f"\nLoading dataset from: {dataset_path}")
    
    # Extract features
    features, labels, class_names = extract_features_from_dataset(dataset_path)
    
    print(f"Total samples: {len(labels)}")
    print(f"Classes: {class_names}")
    
    # Split data (80% train, 20% test)
    # Using stratified split to maintain class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, 
        test_size=0.2, 
        random_state=42, 
        stratify=labels
    )
    
    print(f"\nTrain set: {len(y_train)} samples")
    print(f"Test set: {len(y_test)} samples")
    
    # Test each model
    models_to_test = {
        'Random Forest': 'rf_model.pkl',
        'SVM': 'svm_model.pkl',
        'ANN': 'ann_model.pkl',
    }
    
    results = {}
    
    for model_name, model_file in models_to_test.items():
        model_path = os.path.join(models_dir, model_file)
        
        print(f"\n{'='*70}")
        print(f"TESTING: {model_name}")
        print(f"{'='*70}")
        
        if not os.path.exists(model_path):
            print(f"❌ Model not found: {model_file}")
            continue
        
        try:
            # Load model
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            model = model_data['model']
            scaler = model_data['scaler']
            
            # Scale test data
            X_test_scaled = scaler.transform(X_test)
            
            # Predict
            y_pred = model.predict(X_test_scaled)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[model_name] = accuracy
            
            print(f"\nAccuracy: {accuracy*100:.2f}%")
            
            # Detailed report
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            print("\nConfusion Matrix:")
            print(cm)
            
            # Find most confused classes
            print("\nMost Confused Pairs:")
            confusion_pairs = []
            for i in range(len(class_names)):
                for j in range(len(class_names)):
                    if i != j and cm[i][j] > 0:
                        confusion_pairs.append((class_names[i], class_names[j], cm[i][j]))
            
            confusion_pairs.sort(key=lambda x: x[2], reverse=True)
            for true_class, pred_class, count in confusion_pairs[:5]:
                print(f"  {true_class} → {pred_class}: {count} times")
            
        except Exception as e:
            print(f"❌ Error testing {model_name}: {e}")
    
    # Summary
    print(f"\n{'='*70}")
    print("VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    if results:
        print("\nTest Set Accuracies:")
        for model_name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
            print(f"  {model_name}: {accuracy*100:.2f}%")
        
        best_model = max(results.items(), key=lambda x: x[1])
        print(f"\n🏆 Best Model: {best_model[0]} ({best_model[1]*100:.2f}%)")
    else:
        print("\n❌ No models were successfully tested")
    
    print(f"\n{'='*70}")
    print("RECOMMENDATIONS:")
    print(f"{'='*70}")
    
    if results:
        avg_accuracy = np.mean(list(results.values()))
        
        if avg_accuracy > 0.85:
            print("✅ Excellent performance! Models are ready for deployment.")
        elif avg_accuracy > 0.70:
            print("✓ Good performance! Consider:")
            print("  - Collecting more training images")
            print("  - Focusing on confused weed types")
        else:
            print("⚠️ Performance needs improvement:")
            print("  - Collect significantly more images (100+ per class)")
            print("  - Ensure image quality and variety")
            print("  - Consider using transfer learning with larger models")
    
    print("\n" + "="*70)

if __name__ == '__main__':
    validate_models()
