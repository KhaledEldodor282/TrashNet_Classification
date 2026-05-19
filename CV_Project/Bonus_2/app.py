import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
from torchvision import models, transforms

# ── Classes ───────────────────────────────────────────────────────────────────
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
NUM_CLASSES = 6

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load Model ────────────────────────────────────────────────────────────────
def load_efficientnet(weights_path: str, device: torch.device) -> nn.Module:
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

MODEL = load_efficientnet("efficientnet_best.pth", DEVICE)

# ── Transforms ────────────────────────────────────────────────────────────────
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ── GradCAM ───────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model      = model
        self.gradients  = None
        self.activations = None
        # Hook on last conv block of EfficientNet
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor, class_idx):
        self.model.zero_grad()
        output = self.model(tensor)
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True) # take the dimension as it is
        cam     = torch.relu(cam).squeeze().cpu().numpy() # take the one that effect most

        # Normalize
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

GRADCAM = GradCAM(MODEL)

# ── Overlay heatmap on image ──────────────────────────────────────────────────
def apply_heatmap(original_img: Image.Image, cam: np.ndarray) -> Image.Image:
    img_np  = np.array(original_img.resize((IMG_SIZE, IMG_SIZE)))
    heatmap = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)
    return Image.fromarray(overlay)

# ── TTA Transforms ────────────────────────────────────────────────────────────
tta_transforms = [
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomHorizontalFlip(p=1.0),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE+20, IMG_SIZE+20)),
                        transforms.CenterCrop(IMG_SIZE),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE+20, IMG_SIZE+20)),
                        transforms.RandomCrop(IMG_SIZE),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)),
                        transforms.RandomRotation(degrees=(10, 10)),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
]

# ── Inference ─────────────────────────────────────────────────────────────────
def predict(image):
    if image is None:
        return None, {}

    img = Image.fromarray(image).convert("RGB")

    # TTA for classification
    tta_probs = None
    with torch.no_grad():
        for tf in tta_transforms:
            tensor     = tf(img).unsqueeze(0).to(DEVICE)
            logits     = MODEL(tensor)
            probs_pass = torch.softmax(logits, dim=1).squeeze(0).cpu()
            tta_probs  = probs_pass if tta_probs is None else tta_probs + probs_pass

    probs    = (tta_probs / len(tta_transforms)).numpy()
    pred_idx = int(np.argmax(probs))

    # GradCAM on original (no TTA)
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(True)
    cam         = GRADCAM.generate(tensor, pred_idx)
    heatmap_img = apply_heatmap(img, cam)

    labels = {cls: float(p) for cls, p in zip(CLASSES, probs)}
    return heatmap_img, labels

# ── Gradio UI ─────────────────────────────────────────────────────────────────
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(sources=["upload"], label="📤 Upload Image"),
    outputs=[
        gr.Image(label="🔥 GradCAM — Where the model is looking"),
        gr.Label(num_top_classes=6, label="🗑️ Classification"),
    ],
    title="🗑️ TrashNet Waste Classifier",
    description="Point your camera at any waste item. The model classifies it and shows **where it's looking** via GradCAM heatmap.",
    live=True,
)

if __name__ == "__main__":
    demo.launch()
