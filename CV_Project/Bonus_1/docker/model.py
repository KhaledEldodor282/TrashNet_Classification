import torch
import torch.nn as nn
from torchvision import models

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
NUM_CLASSES = 6
#1280 usually from the EfficientNet-B0 so the sequential take it to our num of classes
def load_efficientnet(weights_path: str, device: torch.device) -> nn.Module:
    """Load EfficientNet-B0 with custom head — best model (94.86%)."""
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 512), nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, 256), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(256, NUM_CLASSES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model
