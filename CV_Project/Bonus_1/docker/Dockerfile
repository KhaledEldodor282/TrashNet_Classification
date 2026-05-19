# ─────────────────────────────────────────────────────────────────────────────
# TrashNet Classifier — CLI inference container
# ─────────────────────────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY model.py   .
COPY predict.py .

# ── Directories (mount at runtime) ───────────────────────────────────────────
RUN mkdir -p /weights /test_images

# ── Environment defaults ──────────────────────────────────────────────────────
ENV EFFICIENTNET_WEIGHTS=/weights/efficientnet_best.pth

# ── Entry point ───────────────────────────────────────────────────────────────
ENTRYPOINT ["python", "predict.py"]
