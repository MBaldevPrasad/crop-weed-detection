# weed_app/utils/deep_features.py
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os

# Use ConvNeXt pretrained on ImageNet
model = models.convnext_base(pretrained=True)
model.classifier = torch.nn.Identity()  # Remove classification head
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def extract_deep_features(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        features = model(image_tensor)
    return features.squeeze().numpy()
