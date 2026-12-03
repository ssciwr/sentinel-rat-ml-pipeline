# Use official Python slim base image
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# copy over the project data
COPY pyproject.toml .
COPY src/ ./src/

# install everything; CPU-only torch/torchvision: their +cpu wheels on the PyTorch index win over
# PyPI's CUDA builds
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu .

EXPOSE 8000

CMD ["python", "-m", "ml_pipeline.main"]
