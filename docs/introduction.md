# Introduction

Sentinel Rat ML Pipeline is a FastAPI service that detects animals in camera-trap images and classifies each detected animal by species. Clients send image paths relative to a watch folder. The service reads the images, runs the detector, then crops each detection labelled `animal` and runs the classifier on the crop. Inference runs on CPU, one image or crop at a time.

The [overview](overview/index.md) explains the HTTP API, operations and the three model tracks. The [developer documentation](developer/index.md) covers tests, architecture, extension points and the Python API.

## Get the repository

Use Git to clone the repository.

```bash
git clone https://github.com/ssciwr/sentinel-rat-ml-pipeline.git
cd sentinel-rat-ml-pipeline
```

## Prerequisites

- Python 3.13 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/) for a host installation.
- Docker with a running daemon if you are deploying in a container.
- A directory of camera-trap images readable by the service and network access to Kaggle and GitHub on the first run with the SpeciesNet baseline.

## Quick start

Install the runtime dependencies from the repository root. Start the server with the baseline detector and classifier. Replace `/path/to/camera-traps` with the directory containing your images.

```bash
uv sync
WATCH_FOLDER_DOCKER=/path/to/camera-traps \
DETECTOR_CONFIG=configs/speciesnet_detector.yaml \
CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml \
uv run python -m ml_pipeline.main
```

The server binds to `0.0.0.0` on port `8000` by default. Change the port with `ML_PIPELINE_PORT`. The service has no built-in authentication. Review the [session security guidance](overview/sessions.md#security) before making it reachable from other machines.

In another terminal, check liveness, load the models and analyze an image. Replace `a.jpg` with a path relative to the watch folder on the server. The first request to `/api/v1/session` downloads the [baseline models](overview/speciesnet.md#baseline-configs) if needed and may take a while.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/v1/session

curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"image_paths": ["a.jpg"]}'
```

Open `http://127.0.0.1:8000/docs` to try the endpoints in FastAPI's interactive docs. The [HTTP API reference](overview/api.md) explains each request and response.

## Basic Docker deployment

Build the image from the repository root and start a container with the baseline configs. Replace `/path/to/camera-traps` with the host's image directory. The mount makes it available at `/data/images`, the default watch folder. The named `/models` volume keeps downloaded weights for subsequent runs.

```bash
docker build -t sentinel-rat-ml-pipeline .
docker run -d --name sentinel-rat \
  -p 127.0.0.1:8000:8000 \
  --env-file .env.example \
  -v /path/to/camera-traps:/data/images:ro \
  -v sentinel-rat-models:/models \
  sentinel-rat-ml-pipeline
```

Use the quick-start requests above to verify the container. See [Docker deployment](overview/docker.md) for volume behavior, Compose and local model bundles, and [operating workflows](overview/workflows.md) for model changes, results and logs.
