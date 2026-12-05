# NextXI report worker.
# Build from the repo root:  docker build -f worker/Dockerfile -t nextxi-worker .
FROM python:3.11-slim

# OpenCV needs libGL/glib even headless; ffmpeg lets cv2 open phone codecs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first for layer caching.
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    "numpy>=2.4.6" "opencv-python>=4.13.0.92" "pandas>=3.0.4" \
    "requests>=2.32" "ultralytics>=8.4.82"

# The analysis package, the worker, and the model weights.
COPY cricket_analysis ./cricket_analysis
COPY worker ./worker
# The pro-reference set; without it reports ship with no pro comparison.
COPY pro ./pro
COPY pro_reference.py ./
COPY yolo26n-pose.pt best-bat-detector.pt best-ball-detector.pt ./

# The image has no .git, so pass the commit for the reported model version:
#   docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) ...
ARG GIT_SHA=unknown
ENV CRICKET_WEIGHTS_DIR=/app \
    CRICKET_GIT_SHA=$GIT_SHA \
    PYTHONUNBUFFERED=1

# PLATFORM_URL and REPORTS_INGEST_SECRET must be provided at runtime.
CMD ["python", "worker/worker.py"]
