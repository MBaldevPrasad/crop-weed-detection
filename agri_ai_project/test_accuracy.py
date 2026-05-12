import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys
sys.path.append('D:/Crop Weed Detection/agri_ai_project')

from weed_app.utils.feature_extraction import extract_features
from weed_app.utils.deep_features import extract_deep_features

def test_current_accuracy():
    dataset_path = "datasets/cottonweed"
    
    print("=" * 60)
    print("TESTING CURRENT MODEL ACCURACY")
    print("=" * 60)
    
    # Load data
    X_manual, X_deep, y = [], [], []
    
    for label in os.listdir(dataset_path):
        class_dir = os.path.join(dataset_path, label)
        if not os.path.isdir(class_dir):
            continue
            
        for file in os.listdir(class_dir):
            if file.endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(class_dir, file)
                try:
                    # Extract both feature types
                    manual_feat = extract_features(img_path)
                    deep_feat = extract_deep_features(img_path)
                    
                    X_manual.append(manual_feat)
                    X_deep.append(deep_feat)
                    y.append(label)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    
    # Split data
    X_man_train, X_man_test, y_train, y_test = train_test_split(
        X_manual, y, test_size=0.2, random_state=42, stratify=y
    )
    X_deep_train, X_deep_test, _, _ = train_test_split(
        X_deep, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nDataset Split:")
    print(f"  Training: {len(y_train)} images")
    print(f"  Testing: {len(y_test)} images")
    print()
    
    # Test Manual Feature Models
    model_dir = "weed_app/models"
    
    try:
        print("Testing Manual Feature Models:")
        print("-" * 60)
        
        # Random Forest
        rf_model = joblib.load(os.path.join(model_dir, 'rf_model.pkl'))
        rf_pred = rf_model.predict(X_man_test)
        rf_acc = accuracy_score(y_test, rf_pred)
        print(f"Random Forest Accuracy: {rf_acc * 100:.2f}%")
        
        # SVM
        svm_model = joblib.load(os.path.join(model_dir, 'svm_model.pkl'))
        svm_pred = svm_model.predict(X_man_test)
        svm_acc = accuracy_score(y_test, svm_pred)
        print(f"SVM Accuracy:           {svm_acc * 100:.2f}%")
        
        # ANN
        ann_model = joblib.load(os.path.join(model_dir, 'ann_model.pkl'))
        ann_pred = ann_model.predict(X_man_test)
        ann_acc = accuracy_score(y_test, ann_pred)
        print(f"ANN Accuracy:           {ann_acc * 100:.2f}%")
        
    except FileNotFoundError:
        print("⚠️  Manual feature models not found. Run training first!")
    
    print()
    
    # Test Deep Feature Model
    try:
        print("Testing Deep Feature Model:")
        print("-" * 60)
        
        deep_rf = joblib.load(os.path.join(model_dir, 'deep_rf.pkl'))
        deep_pred = deep_rf.predict(X_deep_test)
        deep_acc = accuracy_score(y_test, deep_pred)
        print(f"ConvNeXt + RF Accuracy: {deep_acc * 100:.2f}%")
        
    except FileNotFoundError:
        print("⚠️  Deep feature model not found. Run training first!")
    
    print()
    print("=" * 60)
    
    # Detailed report for best model
    if 'deep_pred' in locals():
        print("\nDETAILED CLASSIFICATION REPORT (Deep Model):")
        print("=" * 60)
        print(classification_report(y_test, deep_pred))
        
        print("\nCONFUSION MATRIX:")
        print(confusion_matrix(y_test, deep_pred))

if __name__ == "__main__":
    test_current_accuracy()
