import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pickle
import os
from PIL import Image
from tqdm import tqdm

class WeedDataset(Dataset):
    """Custom Dataset with strong augmentation"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_transforms(is_training=True):
    """Get data transforms with strong augmentation for training"""
    if is_training:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def extract_features_from_model(model, dataloader, device):
    """Extract deep features using pre-trained CNN"""
    model.eval()
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            features = model(images)
            
            # CRITICAL FIX: Flatten features if they have extra dimensions
            if len(features.shape) > 2:
                features = features.view(features.size(0), -1)
            
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
    
    features = np.vstack(features_list)
    labels = np.concatenate(labels_list)
    
    return features, labels

def train_deep_rf(dataset_path, model_save_path, n_splits=5):
    """
    Train deep feature + Random Forest model with cross-validation
    
    Args:
        dataset_path: Path to dataset folder
        model_save_path: Path to save trained model
        n_splits: Number of cross-validation folds
    """
    print("="*60)
    print("IMPROVED DEEP LEARNING + RANDOM FOREST TRAINING")
    print("="*60)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load pre-trained ConvNeXt (using compatible method for your version)
    print("\nLoading pre-trained ConvNeXt model...")
    try:
        base_model = models.convnext_base(pretrained=True)
    except:
        # Fallback for older versions
        base_model = models.resnet50(pretrained=True)
        print("ConvNeXt not available, using ResNet50 instead")
    
    # Remove classification layer to get feature extractor
    if hasattr(base_model, 'classifier'):
        num_features = base_model.classifier[-1].in_features
        base_model.classifier = nn.Identity()
    else:
        num_features = base_model.fc.in_features
        base_model.fc = nn.Identity()
    
    model = base_model.to(device)
    
    # Load dataset
    print(f"\nLoading dataset from: {dataset_path}")
    image_paths = []
    labels = []
    class_names = []
    
    for class_idx, class_name in enumerate(sorted(os.listdir(dataset_path))):
        class_path = os.path.join(dataset_path, class_name)
        if os.path.isdir(class_path):
            class_names.append(class_name)
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(class_path, img_name))
                    labels.append(class_idx)
    
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    print(f"Total images: {len(image_paths)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    
    # Cross-validation
    print(f"\n{'='*60}")
    print(f"STARTING {n_splits}-FOLD CROSS-VALIDATION")
    print(f"{'='*60}")
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_scores = []
    best_score = 0
    best_rf_model = None
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels), 1):
        print(f"\n--- Fold {fold}/{n_splits} ---")
        
        # Split data
        train_paths, val_paths = image_paths[train_idx], image_paths[val_idx]
        train_labels, val_labels = labels[train_idx], labels[val_idx]
        
        # Create datasets with augmentation
        train_dataset = WeedDataset(train_paths, train_labels, get_transforms(is_training=True))
        val_dataset = WeedDataset(val_paths, val_labels, get_transforms(is_training=False))
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # Extract features
        print("Extracting training features...")
        train_features, train_labels_extracted = extract_features_from_model(model, train_loader, device)
        
        print("Extracting validation features...")
        val_features, val_labels_extracted = extract_features_from_model(model, val_loader, device)
        
        print(f"Train features shape: {train_features.shape}")
        print(f"Val features shape: {val_features.shape}")
        
        # Train Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        rf.fit(train_features, train_labels_extracted)
        
        # Evaluate
        val_predictions = rf.predict(val_features)
        fold_accuracy = np.mean(val_predictions == val_labels_extracted)
        fold_scores.append(fold_accuracy)
        
        print(f"Fold {fold} Accuracy: {fold_accuracy*100:.2f}%")
        
        # Save best model
        if fold_accuracy > best_score:
            best_score = fold_accuracy
            best_rf_model = rf
    
    # Final results
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION RESULTS")
    print(f"{'='*60}")
    print(f"Mean Accuracy: {np.mean(fold_scores)*100:.2f}% (+/- {np.std(fold_scores)*100:.2f}%)")
    print(f"Best Fold Accuracy: {best_score*100:.2f}%")
    
    # Train final model on full dataset
    print(f"\n{'='*60}")
    print("TRAINING FINAL MODEL ON FULL DATASET")
    print(f"{'='*60}")
    
    full_dataset = WeedDataset(image_paths, labels, get_transforms(is_training=False))
    full_loader = DataLoader(full_dataset, batch_size=16, shuffle=False)
    
    print("Extracting features from full dataset...")
    full_features, full_labels = extract_features_from_model(model, full_loader, device)
    
    print(f"Full features shape: {full_features.shape}")
    
    print("Training final Random Forest...")
    final_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    final_rf.fit(full_features, full_labels)
    
    # Save model
    print(f"\nSaving model to: {model_save_path}")
    model_data = {
        'rf_model': final_rf,
        'feature_extractor': 'convnext_base',
        'class_names': class_names,
        'cv_mean_accuracy': np.mean(fold_scores),
        'cv_std_accuracy': np.std(fold_scores)
    }
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    with open(model_save_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\n✅ Training complete!")
    print(f"Cross-validation accuracy: {np.mean(fold_scores)*100:.2f}% (+/- {np.std(fold_scores)*100:.2f}%)")
    
    return final_rf, class_names

if __name__ == '__main__':
    # Example usage
    dataset_path = 'datasets/cottonweed'
    model_save_path = 'weed_app/models/deep_rf.pkl'
    
    train_deep_rf(dataset_path, model_save_path, n_splits=5)