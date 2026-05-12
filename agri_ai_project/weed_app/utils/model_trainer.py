import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from tqdm import tqdm

def train_models_with_cv(features, labels, class_names, models_save_dir, n_splits=5):
    """
    Train multiple models with cross-validation and hyperparameter tuning
    
    Args:
        features: Feature matrix
        labels: Label array
        class_names: List of class names
        models_save_dir: Directory to save models
        n_splits: Number of cross-validation folds
    """
    print("="*60)
    print("TRAINING MANUAL FEATURE MODELS WITH CROSS-VALIDATION")
    print("="*60)
    
    # Standardize features
    print("\nStandardizing features...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Handle class imbalance with SMOTE
    print("Applying SMOTE for class balance...")
    smote = SMOTE(random_state=42)
    features_balanced, labels_balanced = smote.fit_resample(features_scaled, labels)
    
    print(f"Original samples: {len(labels)}")
    print(f"After SMOTE: {len(labels_balanced)}")
    
    os.makedirs(models_save_dir, exist_ok=True)
    
    # ==================== RANDOM FOREST ====================
    print(f"\n{'='*60}")
    print("TRAINING RANDOM FOREST")
    print(f"{'='*60}")
    
    rf_params = {
        'n_estimators': [100, 200],
        'max_depth': [15, 20, None],
        'min_samples_split': [2, 5],
        'class_weight': ['balanced']
    }
    
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf_grid = GridSearchCV(rf_base, rf_params, cv=n_splits, scoring='accuracy', n_jobs=-1, verbose=1)
    
    print("Running grid search...")
    rf_grid.fit(features_balanced, labels_balanced)
    
    print(f"\nBest parameters: {rf_grid.best_params_}")
    print(f"Best CV score: {rf_grid.best_score_*100:.2f}%")
    
    rf_model = rf_grid.best_estimator_
    
    # Save Random Forest
    rf_path = os.path.join(models_save_dir, 'rf_model.pkl')
    with open(rf_path, 'wb') as f:
        pickle.dump({
            'model': rf_model,
            'scaler': scaler,
            'class_names': class_names,
            'cv_score': rf_grid.best_score_
        }, f)
    print(f"✅ Saved: {rf_path}")
    
    # ==================== SVM ====================
    print(f"\n{'='*60}")
    print("TRAINING SVM")
    print(f"{'='*60}")
    
    svm_params = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto'],
        'class_weight': ['balanced']
    }
    
    svm_base = SVC(random_state=42, probability=True)
    svm_grid = GridSearchCV(svm_base, svm_params, cv=n_splits, scoring='accuracy', n_jobs=-1, verbose=1)
    
    print("Running grid search...")
    svm_grid.fit(features_balanced, labels_balanced)
    
    print(f"\nBest parameters: {svm_grid.best_params_}")
    print(f"Best CV score: {svm_grid.best_score_*100:.2f}%")
    
    svm_model = svm_grid.best_estimator_
    
    # Save SVM
    svm_path = os.path.join(models_save_dir, 'svm_model.pkl')
    with open(svm_path, 'wb') as f:
        pickle.dump({
            'model': svm_model,
            'scaler': scaler,
            'class_names': class_names,
            'cv_score': svm_grid.best_score_
        }, f)
    print(f"✅ Saved: {svm_path}")
    
    # ==================== ANN (MLP) ====================
    print(f"\n{'='*60}")
    print("TRAINING ARTIFICIAL NEURAL NETWORK")
    print(f"{'='*60}")
    
    ann_params = {
        'hidden_layer_sizes': [(128, 64), (256, 128, 64)],
        'activation': ['relu', 'tanh'],
        'learning_rate_init': [0.001, 0.01],
        'max_iter': [500]
    }
    
    ann_base = MLPClassifier(random_state=42, early_stopping=True)
    ann_grid = GridSearchCV(ann_base, ann_params, cv=n_splits, scoring='accuracy', n_jobs=-1, verbose=1)
    
    print("Running grid search...")
    ann_grid.fit(features_balanced, labels_balanced)
    
    print(f"\nBest parameters: {ann_grid.best_params_}")
    print(f"Best CV score: {ann_grid.best_score_*100:.2f}%")
    
    ann_model = ann_grid.best_estimator_
    
    # Save ANN
    ann_path = os.path.join(models_save_dir, 'ann_model.pkl')
    with open(ann_path, 'wb') as f:
        pickle.dump({
            'model': ann_model,
            'scaler': scaler,
            'class_names': class_names,
            'cv_score': ann_grid.best_score_
        }, f)
    print(f"✅ Saved: {ann_path}")
    
    # ==================== FINAL REPORT ====================
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"Random Forest: {rf_grid.best_score_*100:.2f}%")
    print(f"SVM:           {svm_grid.best_score_*100:.2f}%")
    print(f"ANN:           {ann_grid.best_score_*100:.2f}%")
    print(f"{'='*60}")
    
    return {
        'rf': rf_model,
        'svm': svm_model,
        'ann': ann_model,
        'scaler': scaler
    }

def cross_validate_model(model, features, labels, n_splits=5):
    """
    Perform cross-validation on a single model
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(features, labels), 1):
        X_train, X_val = features[train_idx], features[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]
        
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        fold_scores.append(score)
        
        print(f"Fold {fold}: {score*100:.2f}%")
    
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    
    print(f"\nMean: {mean_score*100:.2f}% (+/- {std_score*100:.2f}%)")
    
    return mean_score, std_score

if __name__ == '__main__':
    # Example usage - assumes features are already extracted
    print("This script should be called from train_all_models.py")
    print("It requires pre-extracted features and labels.")