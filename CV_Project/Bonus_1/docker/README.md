# TrashNet Classifier — Docker Deployment

Waste image classification system using EfficientNet-B0 fine-tuned on the TrashNet dataset.
Classifies images into 6 categories: **cardboard, glass, metal, paper, plastic, trash**.

---

## Project Structure

```
CV_Project/
└── Bonus_1/
    │
    ├── docker/
    │   ├── model.py          # Model architecture (EfficientNet-B0 loader)
    │   ├── predict.py        # CLI inference script
    │   ├── requirements.txt  # Python dependencies
    │   ├── Dockerfile        # Container build instructions
    │   ├── .dockerignore     # Files excluded from the Docker image
    │   └── README.md         # This file
    │
    ├── weights/
    │   └── efficientnet_best.pth   # Trained model weights (download from Kaggle)
    │
    └── Test_Images/
        └── (put your test images here)
```

---

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running

---

## Step 1 — Add test images

Put any image you want to classify inside the `Test_Images/` folder:

```
Bonus_1/
└── Test_Images/
    ├── cardboard.jpg
    ├── plastic.png
    └── trash.jpg
```

---

## Step 2 — Build the Docker image

Open PowerShell inside `Bonus_1/` and run:

```powershell
docker build -t trashnet-api ./docker
```

Only needs to be done **once** (or when code changes).

---

## Step 3 — Run and classify an image

```powershell
docker run --rm `
  -v "C:/Users/HP/Desktop/CV_Project/Bonus_1/weights:/weights" `
  -v "C:/Users/HP/Desktop/CV_Project/Bonus_1/Test_Images:/test_images" `
  trashnet-api cardboard.jpg
```

Replace `cardboard.jpg` with any image name inside your `Test_Images/` folder.

---

## Example output

```
Loading model...
Model ready.

Image      : cardboard.jpg
Prediction : CARDBOARD
Confidence : 97.41%

All classes:
  cardboard    97.4%  ██████████████████████████
  paper         1.5%
  glass         0.5%
  metal         0.3%
  plastic       0.2%
  trash         0.1%
```

---

## Model Info

| Model | Accuracy | Notes |
|-------|----------|-------|
| EfficientNet-B0 | **94.86%** | Fine-tuned, 3-phase progressive unfreezing + TTA |
| TrashCNNv2 | **77.47%** | Custom CNN trained from scratch |
| Classical SVM | **~67%** | HOG + LBP + Color features |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `EFFICIENTNET_WEIGHTS` | `/weights/efficientnet_best.pth` | Path to model weights inside container |
