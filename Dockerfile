FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (saves ~1.5GB vs default CUDA build)
RUN pip install --no-cache-dir \
    torch>=2.1.0 torchvision>=0.16.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN grep -v "^torch" requirements.txt | pip install --no-cache-dir -r /dev/stdin

# Copy backend code and model weights
COPY backend/ ./backend/

# Copy frontend assets served by FastAPI
COPY index.html ./index.html
COPY cornea_detector.js ./cornea_detector.js
COPY cornea_detector_weights.json ./cornea_detector_weights.json
COPY model_data.json ./model_data.json
COPY samples/ ./samples/

EXPOSE 8000

# Render injects PORT automatically
ENV PORT=8000
CMD ["python", "backend/run_server.py"]
