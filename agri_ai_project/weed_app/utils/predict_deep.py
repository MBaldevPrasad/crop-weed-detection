import torch
import pickle
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import sys

def predict_deep(model_path, image_path, device='cpu'):
    """
    Predict using deep learning model
    
    Args:
        model_path: Path to saved deep model (deep_rf.pkl)
        image_path: Path to image file
        device: 'cpu' or 'cuda'
    
    Returns:
        prediction: Predicted class index
        class_name: Predicted class name
        probability: Prediction confidence
    """
    # Load saved model - Try multiple approaches for compatibility
    model_data = None
    
    # Try different pickle loading strategies
    for protocol in [None, 'latin1', 'bytes']:
        try:
            with open(model_path, 'rb') as f:
                if protocol:
                    model_data = pickle.load(f, encoding=protocol)
                else:
                    model_data = pickle.load(f)
            break  # Success! Exit loop
        except (UnicodeDecodeError, pickle.UnpicklingError) as e:
            continue  # Try next method
    
    # If all methods failed, try with pickle protocol 4
    if model_data is None:
        try:
            import pickle5
            with open(model_path, 'rb') as f:
                model_data = pickle5.load(f)
        except:
            # Last resort - reload with different pickle fix
            try:
                with open(model_path, 'rb') as f:
                    # Set encoding to handle Python 2 pickles
                    model_data = pickle.load(f, fix_imports=True, encoding='bytes')
            except Exception as e:
                raise RuntimeError(f"Could not load model file. Error: {e}. Please retrain the model.")
    
    # Extract components
    if isinstance(model_data, dict):
        rf_model = model_data.get('rf_model') or model_data.get(b'rf_model')
        class_names = model_data.get('class_names') or model_data.get(b'class_names')
        feature_extractor_name = model_data.get('feature_extractor', 'convnext_base')
        if isinstance(feature_extractor_name, bytes):
            feature_extractor_name = feature_extractor_name.decode('utf-8')
    else:
        # Old format
        rf_model = model_data
        class_names = None
        feature_extractor_name = 'convnext_base'
    
    # Handle bytes in class_names
    if class_names and isinstance(class_names[0], bytes):
        class_names = [name.decode('utf-8') for name in class_names]
    
    # Load pre-trained CNN for feature extraction
    try:
        if feature_extractor_name == 'convnext_base':
            base_model = models.convnext_base(pretrained=True)
        else:
            base_model = models.resnet50(pretrained=True)
    except:
        # Fallback to ResNet50
        base_model = models.resnet50(pretrained=True)
    
    # Remove classification layer
    if hasattr(base_model, 'classifier'):
        base_model.classifier = nn.Identity()
    else:
        base_model.fc = nn.Identity()
    
    base_model = base_model.to(device)
    base_model.eval()
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Extract features
    with torch.no_grad():
        features = base_model(image_tensor)
        
        # CRITICAL FIX: Flatten features if they have extra dimensions
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
        
        features = features.cpu().numpy()
    
    # Predict using Random Forest
    prediction = rf_model.predict(features)[0]
    
    # Get probability
    probability = None
    if hasattr(rf_model, 'predict_proba'):
        proba = rf_model.predict_proba(features)[0]
        probability = float(max(proba))
    
    # Get class name
    class_name = class_names[prediction] if class_names else str(prediction)
    
    return prediction, class_name, probability