import cv2
import numpy as np
import os
from tqdm import tqdm

def extract_color_features(image):
    """Extract color histogram features"""
    # Convert to HSV for better color representation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Calculate histograms for each channel
    h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256])
    
    # Flatten and normalize
    h_hist = h_hist.flatten() / (h_hist.sum() + 1e-7)
    s_hist = s_hist.flatten() / (s_hist.sum() + 1e-7)
    v_hist = v_hist.flatten() / (v_hist.sum() + 1e-7)
    
    # Also extract mean and std for each channel
    color_moments = []
    for i in range(3):
        channel = hsv[:, :, i]
        color_moments.extend([np.mean(channel), np.std(channel)])
    
    return np.concatenate([h_hist, s_hist, v_hist, color_moments])

def compute_glcm_simple(image, distance=1, angle=0):
    """Simple GLCM computation without scikit-image"""
    # Reduce to 16 gray levels for efficiency
    levels = 16
    image_quantized = (image * (levels / 256)).astype(np.uint8)
    
    # Initialize GLCM matrix
    glcm = np.zeros((levels, levels), dtype=np.float32)
    
    rows, cols = image_quantized.shape
    
    # Calculate offset
    dx = int(distance * np.cos(angle))
    dy = int(distance * np.sin(angle))
    
    # Compute GLCM
    for i in range(rows - abs(dy)):
        for j in range(cols - abs(dx)):
            i_neighbor = i + dy
            j_neighbor = j + dx
            
            if 0 <= i_neighbor < rows and 0 <= j_neighbor < cols:
                gray_level = image_quantized[i, j]
                neighbor_level = image_quantized[i_neighbor, j_neighbor]
                glcm[gray_level, neighbor_level] += 1
    
    # Normalize
    glcm = glcm / (glcm.sum() + 1e-7)
    
    return glcm

def extract_glcm_features(glcm):
    """Extract texture properties from GLCM"""
    # Contrast
    contrast = 0
    for i in range(glcm.shape[0]):
        for j in range(glcm.shape[1]):
            contrast += glcm[i, j] * (i - j) ** 2
    
    # Homogeneity
    homogeneity = 0
    for i in range(glcm.shape[0]):
        for j in range(glcm.shape[1]):
            homogeneity += glcm[i, j] / (1 + abs(i - j))
    
    # Energy
    energy = np.sum(glcm ** 2)
    
    # Correlation
    mean_i = np.sum(np.arange(glcm.shape[0]).reshape(-1, 1) * glcm)
    mean_j = np.sum(np.arange(glcm.shape[1]).reshape(1, -1) * glcm)
    std_i = np.sqrt(np.sum(((np.arange(glcm.shape[0]).reshape(-1, 1) - mean_i) ** 2) * glcm))
    std_j = np.sqrt(np.sum(((np.arange(glcm.shape[1]).reshape(1, -1) - mean_j) ** 2) * glcm))
    
    correlation = 0
    if std_i > 0 and std_j > 0:
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                correlation += ((i - mean_i) * (j - mean_j) * glcm[i, j]) / (std_i * std_j)
    
    # Entropy
    entropy = -np.sum(glcm * np.log2(glcm + 1e-10))
    
    return np.array([contrast, homogeneity, energy, correlation, entropy])

def extract_texture_features(image):
    """Extract texture features using simple GLCM"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Compute GLCM for different angles
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    all_features = []
    
    for angle in angles:
        glcm = compute_glcm_simple(gray, distance=1, angle=angle)
        features = extract_glcm_features(glcm)
        all_features.extend(features)
    
    # Add simple texture measures
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    
    # Variance (measure of texture roughness)
    variance = np.var(gray)
    
    all_features.extend([edge_density, variance])
    
    return np.array(all_features)

def extract_shape_features(image):
    """Extract shape-based features"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return np.zeros(7)
    
    # Get largest contour
    contour = max(contours, key=cv2.contourArea)
    
    # Calculate features
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    # Avoid division by zero
    if perimeter == 0:
        return np.zeros(7)
    
    # Circularity
    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
    
    # Aspect ratio
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0
    
    # Extent (area / bounding box area)
    extent = float(area) / (w * h) if (w * h) > 0 else 0
    
    # Solidity (area / convex hull area)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0
    
    # Equivalent diameter
    equiv_diameter = np.sqrt(4 * area / np.pi)
    
    return np.array([area, perimeter, circularity, aspect_ratio, 
                     extent, solidity, equiv_diameter])

def extract_features(image_path):
    """
    Extract combined features from a single image
    
    Args:
        image_path: Path to image file
    
    Returns:
        Combined feature vector
    """
    # Read image
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Resize for consistency
    image = cv2.resize(image, (224, 224))
    
    # Extract all features
    color_features = extract_color_features(image)
    texture_features = extract_texture_features(image)
    shape_features = extract_shape_features(image)
    
    # Combine all features
    features = np.concatenate([color_features, texture_features, shape_features])
    
    return features

def extract_features_from_dataset(dataset_path):
    """
    Extract features from all images in the dataset
    
    Args:
        dataset_path: Path to dataset folder containing class subfolders
    
    Returns:
        features: numpy array of shape (n_samples, n_features)
        labels: numpy array of shape (n_samples,)
        class_names: list of class names
    """
    print(f"Extracting features from dataset: {dataset_path}")
    
    features_list = []
    labels_list = []
    class_names = []
    
    # Get all class folders
    class_folders = sorted([f for f in os.listdir(dataset_path) 
                           if os.path.isdir(os.path.join(dataset_path, f))])
    
    print(f"Found {len(class_folders)} classes: {class_folders}")
    
    # Process each class
    for class_idx, class_name in enumerate(class_folders):
        class_path = os.path.join(dataset_path, class_name)
        class_names.append(class_name)
        
        # Get all images in this class
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"\nProcessing {class_name}: {len(image_files)} images")
        
        # Extract features from each image
        for img_file in tqdm(image_files, desc=f"  {class_name}"):
            img_path = os.path.join(class_path, img_file)
            
            try:
                features = extract_features(img_path)
                features_list.append(features)
                labels_list.append(class_idx)
            except Exception as e:
                print(f"\n  Warning: Could not process {img_file}: {e}")
                continue
    
    # Convert to numpy arrays
    features = np.array(features_list)
    labels = np.array(labels_list)
    
    print(f"\n{'='*60}")
    print(f"Feature extraction complete!")
    print(f"Total samples: {len(labels)}")
    print(f"Feature vector size: {features.shape[1]}")
    print(f"Classes: {class_names}")
    print(f"{'='*60}\n")
    
    return features, labels, class_names

if __name__ == '__main__':
    # Test feature extraction
    dataset_path = 'datasets/cottonweed'
    
    if os.path.exists(dataset_path):
        features, labels, class_names = extract_features_from_dataset(dataset_path)
        print(f"Successfully extracted {features.shape[0]} feature vectors!")
        print(f"Feature dimension: {features.shape[1]}")
    else:
        print(f"Dataset not found at: {dataset_path}")