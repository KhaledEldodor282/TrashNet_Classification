# 🗑️ TrashNet Waste Classification

> **CIE-552 Computer Vision** — Comprehensive study comparing Classical ML, Custom CNN, and Transfer Learning for waste material classification on the TrashNet dataset.

---

## 👥 Team

| Name | ID |
|------|----|
| Khaled Mahmoud | 202200282 |
| Saeed Sallam | 202200117 |
| Salim Mohamed | 202200293 |
| Mohamed Tolba | — |

---

## 📊 Results Summary

| Model | Test Accuracy |
|-------|:---:|
| HOG + LBP + SVM (Classical) | 69.2% |
| TrashCNNv2 (From Scratch) | 76.7% |
| EfficientNet-B0 Phase 1 | ~85% |
| EfficientNet-B0 Phase 2 | 88.93% |
| EfficientNet-B0 Phase 3 | 90.51% |
| **EfficientNet-B0 + TTA** | **94.86%** |

---

## 📁 Dataset

**TrashNet** — 2,527 images across 6 waste categories:

| Class | Images |
|-------|--------|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |

Split: **80% train / 10% val / 10% test** (stratified)

---

## 🏗️ Project Structure

```
CV_Project/
├── NoteBook/
│   └── TrashNet_Classification.ipynb   # Main notebook (all experiments)
├── Bonus_1/
│   ├── docker/
│   │   ├── Dockerfile
│   │   ├── model.py
│   │   ├── predict.py
│   │   └── requirements.txt
│   ├── weights/                        # Model checkpoint (.pth)
│   └── Test_Images/                    # Sample test images
├── Bonus_2/
│   ├── app.py                          # Gradio web application
│   └── requirements.txt
├── Technical_Paper/
│   └── Technical_Paper.pdf
└── paper_images/                       # Figures used in the paper
```

---

## 🔬 Experiments

### Experiment 1 — Transfer Learning (EfficientNet-B0)

Progressive unfreezing in **3 phases**:

| Phase | Unfrozen Params | Epochs | Val Accuracy |
|-------|----------------|--------|:---:|
| Phase 1 | Head only (45K) | 10 | ~85% |
| Phase 2 | Last 2 blocks + head (1.2M) | 20 | 88.93% |
| Phase 3 | Full network (5.3M) | 15 | 90.51% |
| + TTA | — | — | **94.86%** |

**Key techniques:**
- Differential learning rates (backbone `1e-4` / head `5e-4`)
- Gradient clipping (`max_norm=1.0`)
- Label smoothing (`ε=0.1`)
- CosineAnnealingLR scheduler
- Test-Time Augmentation (5 passes, averaged softmax)

---

### Experiment 2 — Data Augmentation Impact

Compared **no augmentation** vs **light augmentation** on TrashCNNv2 (50 epochs):

| Condition | Test Accuracy |
|-----------|:---:|
| No Augmentation | 83.40% |
| With Augmentation | 77.47% |

> Augmentation needs more epochs to show its benefit — the model needs more gradient updates to converge when every image looks different each epoch.

---

### Experiment 3 — Color Space Comparison

Trained a fresh TrashCNNv2 under each color space:

| Color Space | Test Accuracy |
|-------------|:---:|
| RGB | 77.87% |
| HSV | 75.49% |
| **Grayscale** | **78.66%** |

> Waste classification depends more on **texture** than color. Grayscale forces the CNN to focus entirely on surface patterns.

---

### Experiment 4 — Robustness under Synthetic Distortions

Tested EfficientNet-B0 (clean baseline: **92.49%**) against 6 distortions:

| Distortion | Accuracy | Drop |
|------------|:---:|:---:|
| Clean | 92.49% | — |
| Rotation 30° | 90.51% | -1.98% |
| Low Brightness | 89.72% | -2.77% |
| Gaussian Noise | 82.61% | -9.88% |
| Gaussian Blur | 81.82% | -10.67% |
| Combined | 74.31% | -18.18% |
| **High Brightness** | **56.92%** | **-35.57%** |

> High brightness destroys all texture information → model sees near-white pixels with no discriminative signal.

---

## 🧠 Model Architectures

### Classical Pipeline
```
Image (128×128) → HOG (8100-d) + LBP (256-d) + RGB Hist + HSV Hist
               → Feature Vector (8654-d) → StandardScaler → SVM (RBF)
```

### TrashCNNv2 (From Scratch)
```
Input 224×224×3
→ Block1: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool  [112×112×32]
→ Block2: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool  [56×56×64]
→ Block3: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool  [28×28×128]
→ Block4: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool  [14×14×256]
→ Block5: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool  [7×7×512]
→ GlobalAvgPool → [512]
→ Dropout(0.5) → Linear(512→256) → ReLU → Dropout(0.3) → Linear(256→6)
```
~7.2M parameters

### EfficientNet-B0 (Transfer Learning)
```
Backbone: EfficientNet-B0 features (pretrained ImageNet) → 1280-d
Head: Dropout(0.4) → Linear(1280→512) → ReLU
    → Dropout(0.3) → Linear(512→256)  → ReLU
    → Dropout(0.2) → Linear(256→6)
```
~5.3M parameters

---

## 🐳 Bonus 1 — Docker CLI Inference

Run inference on any image from the command line:

```powershell
docker build -t trashnet-api ./Bonus_1/docker

docker run --rm `
  -v "C:/path/to/weights:/weights" `
  -v "C:/path/to/images:/test_images" `
  trashnet-api image.jpg
```

**Output:**
```
Model ready.

Image      : glass112.jpg
Prediction : GLASS
Confidence : 92.49%

All classes:
  glass        92.5%  ████████████████████████████
  trash         4.4%  █
  cardboard     1.3%
  metal         0.9%
  paper         0.7%
  plastic       0.3%
```

---

## 🌐 Bonus 2 — Gradio Web App with GradCAM

Interactive web interface with GradCAM heatmap visualization:

```bash
cd Bonus_2
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:7860` in your browser.

**Features:**
- Upload any waste image
- Instant classification with confidence scores
- GradCAM heatmap showing **where the model is looking**
- TTA (5-pass averaging) for more accurate predictions

---

## ⚙️ Requirements

```
torch>=2.0
torchvision
numpy
pillow
opencv-python
scikit-learn
scikit-image
gradio
```

---

## 📄 Paper

Full technical paper available in `Technical_Paper/Technical_Paper_Final.pdf`

Sections:
1. Introduction
2. Related Work
3. Methodology
4. Experiments & Results
5. Bonus Work — Deployment
6. Discussion
7. Conclusion
