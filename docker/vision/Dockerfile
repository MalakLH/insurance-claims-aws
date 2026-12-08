FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
COPY docker/vision/requirements.txt .

RUN pip install --no-cache-dir \
    torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining vision dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and trained model artifacts
COPY src/contracts/ src/contracts/
COPY src/core/ src/core/
COPY src/vision/ src/vision/
COPY artifacts/yolo_cardd_v1/ artifacts/yolo_cardd_v1/

# Ensure Python package resolution
RUN touch src/__init__.py \
    src/contracts/__init__.py \
    src/vision/__init__.py

EXPOSE 8080

# SageMaker-compatible entrypoint
RUN printf '#!/bin/bash\nexec uvicorn src.vision.serve:app --host 0.0.0.0 --port 8080\n' \
    > /start.sh && chmod +x /start.sh

ENTRYPOINT ["/bin/bash", "/start.sh"]