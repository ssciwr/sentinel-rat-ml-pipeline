# Docker

## Image

The [Dockerfile](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/Dockerfile) builds on `python:3.13-slim`. It copies `pyproject.toml`, `src/` and `configs/` into `/app` and installs the project with `pip install .`. Dependency versions are resolved when the image is built, not pinned. `torch` and `torchvision` come from the CPU-only PyTorch index, and the image adds the system libraries that the OpenCV build required by ultralytics and by SpeciesNet's dependencies (yolov5 and sahi) needs. The image contains no model weights and no images: models are downloaded on first use or copied in. It declares one volume, `/models`, for uploaded bundles and weights and for the download caches. `HF_HOME=/models/cache/huggingface` and `KAGGLEHUB_CACHE=/models/cache/kagglehub` point the Hugging Face and Kaggle caches into it. It sets `YOLO_AUTOINSTALL=false`, so ultralytics does not install missing packages at runtime; local runs keep ultralytics' default (auto-install on) unless you set that variable. It exposes port 8000 and starts `python -m ml_pipeline.main`.

```bash
docker build -t sentinel-rat-ml-pipeline .
```

## Configuration

The container is configured through environment variables and volumes.

| Setting | How | Meaning |
| --- | --- | --- |
| `DETECTOR_CONFIG`, `CLASSIFIER_CONFIG` | `--env-file .env` or `-e` | Paths **inside the container** of the model config files. Relative paths resolve against the working directory `/app`, so `configs/speciesnet_detector.yaml` selects the baseline config built into the image. |
| `WATCH_FOLDER_DOCKER` | `-e` | Folder inside the container that request image paths are relative to (default `/data/images`). Mount the images there. |
| `ML_PIPELINE_PORT` | `-e` | Port the server listens on (default `8000`). If you change it, map that port with `-p`. |
| Images | `-v <host dir>:/data/images:ro` | Mount the image folder read-only at `WATCH_FOLDER_DOCKER`. Clients send paths relative to it. |
| Models | `-v <host dir or volume>:/models` | Writable (see [Security](sessions.md#security)). Holds config files, ONNX bundles, YOLO weights files and local model folders, and the download caches (`cache/huggingface`, `cache/kagglehub`). Use container paths such as `/models/<name>` in the config files. Without a mount, Docker creates an anonymous volume here (see [Adding a model on the server](#adding-a-model-on-the-server)). |

The service does not read `.env` files itself; `--env-file` passes the variables to the container. YOLO asset names such as `yolo26n.pt` are downloaded into the working directory `/app`, which is lost with the container, so name a weights file under `/models` for production use.

## Run the baseline models in Docker

This runs the SpeciesNet baseline against a folder of camera-trap images. [`.env.example`](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/.env.example) holds the two settings:

```bash
cp .env.example .env     # DETECTOR_CONFIG=configs/speciesnet_detector.yaml
                         # CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml

docker build -t sentinel-rat-ml-pipeline .

docker run -d --name sentinel-rat \
  -p 127.0.0.1:8000:8000 \
  --env-file .env \
  -v /data/camera-traps:/data/images:ro \
  -v sentinel-rat-models:/models \
  sentinel-rat-ml-pipeline

# the server is up as soon as /health answers; the models are not loaded yet
curl http://127.0.0.1:8000/health

# the first session request builds the session and downloads the models (this takes a while)
curl http://127.0.0.1:8000/api/v1/session

# analyze images, using their paths relative to the watch folder
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_paths": ["CAM01/CAM01_image_20260728T170840Z.jpg"]}'

docker logs sentinel-rat     # tracebacks of failed session builds are logged here
docker stop sentinel-rat && docker rm sentinel-rat
```

If the first request answers 503, the response `detail` and `docker logs` name the cause (unset variable, missing config file, failed download).

## Run a local ONNX bundle in Docker

Keep the deployment configs and bundles in one host folder, here `./models`:

```
models/
  detector.yaml            # type: OnnxDetector, bundle_path: /models/animal-detector, conf_limit: 0.25
  classifier.yaml          # type: OnnxClassifier, bundle_path: /models/rodent-classifier, conf_limit: 0.25
  animal-detector/         # bundle: config.yaml, model.onnx, README.md
  rodent-classifier/       # bundle: config.yaml, model.onnx, README.md
```

The paths in the YAML files are container paths. Mount the folder at `/models` (writable, the download caches go there too) and point the settings at the files:

```bash
docker run -d --name sentinel-rat \
  -p 127.0.0.1:8000:8000 \
  -e DETECTOR_CONFIG=/models/detector.yaml \
  -e CLASSIFIER_CONFIG=/models/classifier.yaml \
  -v "$PWD/models":/models \
  -v /data/camera-traps:/data/images:ro \
  sentinel-rat-ml-pipeline

curl http://127.0.0.1:8000/api/v1/session    # the cards show source and weights of the bundles
```

After editing a bundle or a config file, reload the models without restarting the container: `curl -X POST http://127.0.0.1:8000/api/v1/session`.

## Docker Compose

```yaml
services:
  ml-pipeline:
    image: sentinel-rat-ml-pipeline
    build: .
    ports:
      - "127.0.0.1:8000:8000"
    env_file: .env
    volumes:
      - /data/camera-traps:/data/images:ro
      - <host dir or named volume>:/models
    restart: unless-stopped
    healthcheck:
      # the slim image has no curl
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
      interval: 30s
      timeout: 5s
      retries: 3
```

This is a guide for the upstream integration; the repository ships no compose file. Replace `<host dir or named volume>` with a host folder such as `./models`, or with a named volume (then also list it under a top-level `volumes:` key). Without the `/models` line, `/models` is an anonymous volume.

Start it with `docker compose up -d`. The health check only shows that the server is up; it does not build the session. Because the service has no authentication, publish the port only to trusted networks, e.g. `"127.0.0.1:8000:8000"`.

## Adding a model on the server

- With a host folder mounted at `/models`, copy the bundle into that folder.
- With a named or anonymous volume (also when nothing is mounted), copy it into the running container: `docker cp ./animal-detector sentinel-rat:/models/` for the `docker run` container above, or `docker compose cp ./animal-detector ml-pipeline:/models/` with Compose.

Then replace the session with `POST /api/v1/session` and the body `{"detector": {"type": "OnnxDetector", "bundle_path": "/models/animal-detector", "conf_limit": 0.25}}`, or reference the bundle in a config file and reload.

To use an uploaded model after a restart, name it in a config file under `/models` and point `DETECTOR_CONFIG` or `CLASSIFIER_CONFIG` at that file.

What happens to the files in `/models`:

| | Host folder or named volume | Anonymous volume |
| --- | --- | --- |
| `docker restart` | kept | kept |
| Container recreated (`docker compose up` after a change) | kept | kept |
| `docker compose down`, `docker rm` | kept | not reused by the next container; left orphaned on disk |
| `docker rm -v` | kept | deleted |
| `docker compose down -v` | host folder kept; named volume declared in the compose file deleted, unless `external` | deleted |

Pitfalls:

- Create a host folder before the first start. Otherwise Docker creates it as root.
- Downloads into `/models/cache` are owned by root, because the container runs as root.
