FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU-only wheels first
COPY docker/vision/requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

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

ENTRYPOINT ["uvicorn", "src.vision.serve:app", "--host", "0.0.0.0", "--port", "8080"]
