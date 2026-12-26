# Production Dockerfile for AttendEase Face Recognition Service (FastAPI + InsightFace buffalo_l CPU)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/attendease

# System libraries required by opencv-python, ONNX Runtime, and InsightFace wheel builds
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 attendease \
    && useradd --system --uid 1001 --gid attendease --create-home --home-dir /home/attendease attendease

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only runtime source files (never .env or face_storage.json)
COPY --chown=attendease:attendease config.py db.py main.py validation.py ./

RUN mkdir -p /home/attendease/.insightface \
    && chown -R attendease:attendease /home/attendease/.insightface

USER attendease:attendease

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
