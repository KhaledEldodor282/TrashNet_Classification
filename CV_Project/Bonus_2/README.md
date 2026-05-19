---
title: TrashNet Classifier
emoji: 🗑️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.31.0
app_file: app.py
pinned: false
license: mit
---

# TrashNet Classifier — Gradio Web App

Interactive waste classification web app with live camera support.
Deployed on Hugging Face Spaces.

---

## Project Structure

```
Bonus_2/
├── app.py                  # Gradio application
├── requirements.txt        # Python dependencies
├── efficientnet_best.pth   # Model weights (copy from Bonus_1/weights/)
└── README.md               # This file
```

---

## How to Deploy on Hugging Face Spaces

### Step 1 — Create account
Go to [huggingface.co](https://huggingface.co) and create a free account.


### Step 2 — Done
Your app will be live at:
```
https://huggingface.co/spaces/YOUR_USERNAME/trashnet-classifier
```

---

## How to Use

1. Upload any photo and wait for the results.

---

## Model Info

| Model | Accuracy |
|-------|----------|
| EfficientNet-B0 + TTA | **94.86%** |
