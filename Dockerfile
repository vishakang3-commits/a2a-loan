FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install Tesseract OCR, PDF processing utilities, and OpenCV/PyMuPDF runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --default-timeout=30 --retries 8 --upgrade pip

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir --default-timeout=25 --retries 12 -r requirements.txt

# Copy application source and frontend static assets (.env excluded via .dockerignore)
COPY agents/ ./agents/
COPY common/ ./common/
COPY underwriting/ ./underwriting/
COPY static/ ./static/
COPY run_network.py test_network.py .env.example ./

# Create non-root user and ensure runtime .env write path (if Portal UI config is used) is writable
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

ENV ALLOW_RUNTIME_KEY_CONFIG=false \
    ALLOW_SELF_REGISTRATION=false

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import json, os, sys, urllib.request; port = os.getenv('PORT', '8000'); r = urllib.request.urlopen(f'http://127.0.0.1:{port}/health/cluster', timeout=4); data = json.loads(r.read().decode()); sys.exit(0 if r.status == 200 and data.get('status') == 'healthy' else 1)"

CMD ["python", "run_network.py"]
