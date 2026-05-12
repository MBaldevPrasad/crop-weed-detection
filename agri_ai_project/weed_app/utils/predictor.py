import pickle
import numpy as np

def load_model(model_path):
    """Load model from pickle file"""
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    # Check if it's the new format (dict with 'model' key) or old format (just model)
    if isinstance(model_data, dict):
        return model_data['model'], model_data.get('scaler'), model_data.get('class_names')
    else:
        # Old format - just the model
        return model_data, None, None

def predict_class(model_path, features):
    """
    Predict class using a trained model
    
    Args:
        model_path: Path to saved model
        features: Feature vector (numpy array)
    
    Returns:
        prediction: Predicted class index
        probability: Prediction probability (if available)
    """
    model, scaler, class_names = load_model(model_path)
    
    # Reshape if needed
    if len(features.shape) == 1:
        features = features.reshape(1, -1)
    
    # Scale features if scaler is available
    if scaler is not None:
        features = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features)[0]
    
    # Get probability if available
    probability = None
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(features)[0]
            probability = float(np.max(proba))
        except:
            probability = None
    
    return prediction, probability