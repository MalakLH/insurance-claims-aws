FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV (including libgl1 for Ultralytics)
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU-only wheels first (separate from requirements to ensure CPU-only index is used)
COPY docker/vision/requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir ultralytics>=8.3.0 opencv-python-headless>=4.10.0 fastapi>=0.115.0 uvicorn[standard]>=0.32.0 boto3>=1.35.0 pydantic>=2.9.0 pydantic-settings>=2.6.0 numpy>=1.26.0 pillow>=10.4.0

# Copy source code and artifacts
COPY src/contracts/ src/contracts/
COPY src/core/ src/core/
COPY src/scoring/severity.py src/scoring/severity.py
COPY src/scoring/__init__.py src/scoring/__init__.py
COPY src/vision/ src/vision/
COPY artifacts/yolo_cardd_v1/ artifacts/yolo_cardd_v1/

# Create __init__.py files for Python module resolution
RUN touch src/__init__.py src/contracts/__init__.py src/scoring/__init__.py src/vision/__init__.py

EXPOSE 8080

# SageMaker-compatible: wrapper script that handles 'serve' argument
# SageMaker invokes with 'docker run <image> serve', so we need to ignore extra args
RUN echo '#!/bin/bash\nexec uvicorn src.vision.serve:app --host 0.0.0.0 --port 8080' > /start.sh && chmod +x /start.sh
ENTRYPOINT ["/bin/bash", "/start.sh"]
