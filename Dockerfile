# Use official Python slim base image
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# ultralytics must not install packages into the running container
ENV YOLO_AUTOINSTALL=false
# downloaded models (Hugging Face Hub, Kaggle) go under /models, next to uploaded bundles, so one
# volume holds all models and they survive container recreation
ENV HF_HOME=/models/cache/huggingface
ENV KAGGLEHUB_CACHE=/models/cache/kagglehub

# ultralytics and yolov5 pull in the GUI build of OpenCV, which needs these libraries
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# copy over the project data
COPY pyproject.toml .
COPY src/ ./src/
COPY configs/ ./configs/

# install everything; CPU-only torch/torchvision: their +cpu wheels on the PyTorch index win over
# PyPI's CUDA builds
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu .

# declared after the last RUN: anything a later RUN wrote to /models would be discarded
VOLUME /models

EXPOSE 8000

CMD ["python", "-m", "ml_pipeline.main"]
