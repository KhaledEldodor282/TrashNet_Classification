import sys
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import CLASSES, load_efficientnet

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Paths ─────────────────────────────────────────────────────────────────────
WEIGHTS_PATH    = os.getenv("EFFICIENTNET_WEIGHTS", "/weights/efficientnet_best.pth")
TEST_IMAGES_DIR = "/test_images"

# ── Preprocessing ─────────────────────────────────────────────────────────────
IMG_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Single pass transform
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# TTA transforms 
tta_transforms = [
    transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)]),
    transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)]),
    transforms.Compose([
        transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)]),
    transforms.Compose([
        transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)]),
    transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(degrees=(10, 10)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)]),
]

# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading model ...")
model = load_efficientnet(WEIGHTS_PATH, DEVICE)
print("Model ready.\n")

image_name = sys.argv[1]
image_path = os.path.join(TEST_IMAGES_DIR, image_name)

if not os.path.exists(image_path):
    print(f"❌ Image not found: {image_path}")
    sys.exit(1)

# ── Inference with TTA (5 passes) ────────────────────────────────────────────
img = Image.open(image_path).convert("RGB")

tta_probs = None
with torch.no_grad():
    for tf in tta_transforms:
        tensor     = tf(img).unsqueeze(0).to(DEVICE)
        logits     = model(tensor)
        probs_pass = torch.softmax(logits, dim=1).squeeze(0).cpu()
        tta_probs  = probs_pass if tta_probs is None else tta_probs + probs_pass

probs    = (tta_probs / len(tta_transforms)).numpy()
pred_idx = int(np.argmax(probs))

# ── Print result ──────────────────────────────────────────────────────────────
print(f"Image      : {image_name}")
print(f"Prediction : {CLASSES[pred_idx].upper()}")
print(f"Confidence : {probs[pred_idx]*100:.2f}%")
print("\nAll classes:")
for cls, p in sorted(zip(CLASSES, probs), key=lambda x: -x[1]):
    bar = "█" * int(p * 30)
    print(f"  {cls:<12} {p*100:5.1f}%  {bar}")
