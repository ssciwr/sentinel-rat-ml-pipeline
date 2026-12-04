# Sentinel Rat ML Pipeline

[![CI](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ssciwr/sentinel-rat-ml-pipeline/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/ssciwr/sentinel-rat-ml-pipeline/graph/badge.svg)](https://codecov.io/gh/ssciwr/sentinel-rat-ml-pipeline)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

## Table of contents

- [Overview](#overview)
- [Status](#status)
- [Quick start](#quick-start)
- [API reference](#api-reference)
  - [Conventions](#conventions)
  - [POST /api/v1/analyze](#post-apiv1analyze)
  - [GET /api/v1/session](#get-apiv1session)
  - [POST /api/v1/session](#post-apiv1session)
  - [GET /health](#get-health)
  - [GET / (service info)](#get--service-info)
- [Sessions](#sessions)
  - [What a session is](#what-a-session-is)
  - [Lifecycle and behaviour](#lifecycle-and-behaviour)
  - [Querying and replacing the session](#querying-and-replacing-the-session)
  - [Security](#security)
- [Model deployments](#model-deployments)
  - [Deployment configs](#deployment-configs)
  - [ONNX deployment](#onnx-deployment)
  - [SpeciesNet deployment](#speciesnet-deployment)
  - [YOLO deployment](#yolo-deployment)
  - [Baseline configs](#baseline-configs)
- [Docker](#docker)
  - [Image](#image)
  - [Configuration](#configuration)
  - [Example: run the baseline models in Docker](#example-run-the-baseline-models-in-docker)
  - [Example: run a local ONNX bundle in Docker](#example-run-a-local-onnx-bundle-in-docker)
  - [Example: Docker Compose](#example-docker-compose)
  - [Adding a model on the server](#adding-a-model-on-the-server)
- [For developers](#for-developers)
  - [Setup and tests](#setup-and-tests)
  - [Modules](#modules)
  - [Class diagrams](#class-diagrams)
  - [Flow of configuration and data](#flow-of-configuration-and-data)
  - [Adding a model type](#adding-a-model-type)

## Overview

FastAPI microservice that detects animals in camera-trap images and classifies each detected animal by species. A client sends image paths relative to a watch folder; the service loads the images, runs a detector on each, crops every detection labelled `animal` and runs a classifier on the crop. Inference runs on CPU, one image or crop at a time.

Models are chosen by deployment configs, not by code. Supported model types: `SpeciesnetDetector` and `SpeciesnetClassifier` (the validation baseline), `YoloDetector` and `YoloClassifier` (ultralytics weights), and `OnnxDetector` and `OnnxClassifier` (versioned bundles, shared with the [experiments repository](https://github.com/ssciwr/smartrodent_experiments)). The running detector and classifier form the **session**, which can be inspected and replaced at runtime through the API.

Developers: see [For developers](#for-developers) for the module overview, class diagrams and the flow of configuration and data.

## Status

- **Working:** the analysis endpoint, the session endpoints with model cards and rollback on failed rebuilds, all six model types, the ONNX bundle contract (local or pinned Hugging Face Hub commit), and the SpeciesNet v4.0.3 baseline configs.
- **Limits:**
  - Inference is CPU only and processes one image at a time; there is no batching.
  - The service assumes a single client that sends requests one at a time and has no locking.
  - The service has no authentication: anyone who can reach its port can call every endpoint, including `POST /api/v1/session`, which decides which models the server loads. Run it only on a trusted network (see [Security](#security)).
- **Not implemented:**
  - GPU inference: The deployment target has no GPU
  - Model calibration: The service does not calibrate probabilities; any calibration is part of the exported graph and is described in the model card.
  - Geofencing: This package does not implement any kind of geofencing. Speciesnet allows geofencing by default to filter species by location, but the service does not implement it because of its particular behavior of rolling up the result to a higher biological level if the top result is not allowed in a given region, and to keep things simpler. The classifier's taxonomy (SpeciesNet's label file, a YOLO config's `classes` or an ONNX bundle's `classes`) is the only source of species information.

## Quick start

Use Python 3.13 or later and [uv](https://docs.astral.sh/uv/) as a Python virtual environment manager. From the repository root, install the dependencies and start the service with the baseline model configs:

```bash
uv sync
DETECTOR_CONFIG=configs/speciesnet_detector.yaml \
CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml \
uv run python -m ml_pipeline.main
```

The service binds to `0.0.0.0` (so other machines can reach it, not only `localhost`) on the port in `ML_PIPELINE_PORT` (default `8000`). The first request that needs the models downloads them (see [Baseline configs](#baseline-configs)), so it can take a while. In another terminal, inspect the session and analyze images by using the API endpoints. The service reads the image files itself, so `image_paths` are paths relative to the watch folder `WATCH_FOLDER_DOCKER` (default `/data/images`) on the machine where the service runs (inside the container when using Docker), not paths on the client's machine:

```bash
curl http://127.0.0.1:8000/api/v1/session

curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_paths": ["a.jpg", "b.jpg"]}'
```

Interactive API docs (generated by FastAPI) are served at `/docs`. To run in a container instead, see [Docker](#docker).

## API reference

| Endpoint | Purpose |
| --- | --- |
| [`POST /api/v1/analyze`](#post-apiv1analyze) | Detect animals in the listed images and classify their species |
| [`GET /api/v1/session`](#get-apiv1session) | Describe the running models (returns model cards) |
| [`POST /api/v1/session`](#post-apiv1session) | Build a new session and replace the running one |
| [`GET /health`](#get-health) | Liveness check |
| [`GET /`](#get--service-info) | Service name and links |

### Conventions

- Requests and responses are JSON (`Content-Type: application/json`).
- Image paths are paths **on the server's file system** (inside the container when running in Docker).
- `GET /api/v1/session` and `/analyze` need a running session; it is built on first use (see [Sessions](#sessions)).
- Status codes:

| Status | Meaning |
| --- | --- |
| 200 | Success. For `/analyze` this includes images that could not be read: they are logged and left out of `results`. |
| 422 | The request is invalid: malformed body, empty `image_paths`, or (`POST /session`) an invalid model config, including a detector whose labels (after `label_map`) lack `animal`. |
| 502 | `POST /session` only: a model download failed, from the Hugging Face Hub (`hf_repo`: ONNX bundle or YOLO weights) or inside the SpeciesNet SDK (Kaggle, GitHub, `hf:` model ids). |
| 503 | There is no session and it cannot be built (setting unset, invalid config, download failure). The body's `detail` gives the reason. The next request tries again. |
| 500 | A model failed on a loaded image. This is a server fault and is not reported per image. |

### POST /api/v1/analyze

**Purpose.** Run the full pipeline on the listed images: detect objects, then classify the species of every detected animal. This is a convenience for sending several paths in one request; each image is still processed on its own.

**Usage.** Send paths of image files, relative to the watch folder `WATCH_FOLDER_DOCKER`. For every image the service loads the image once, runs the detector, crops each detection of class `animal` and runs the classifier on the crop. Images are processed one at a time, in request order. An image that can't be read (missing, not an image, too large, or outside the watch folder) is logged and left out of the results, so the rest of the batch is still analyzed.

**Request.** A non-empty list of image paths relative to the watch folder. An empty list is rejected with 422. An absolute path, a path that escapes the folder (`..`, or a symlink pointing outside) and a path containing a NUL byte are logged and left out of the results.

```json
{
  "image_paths": ["CAM01/CAM01_image_20260728T170840Z.jpg", "CAM01/CAM01_image_20260728T170905Z.jpg"]
}
```

**Response.** One result per requested image that could be read, in request order. Each result holds one entry in `detections` per detected object, each with zero or more `classifications` (species or, if no single class is confident enough, higher taxa).

```json
{
  "results": [
    {
      "image_path": "CAM01/CAM01_image_20260728T170840Z.jpg",
      "detection_model": {"name": "speciesnet-detector", "version": "v4.0.3b", "description": "..."},
      "classification_model": {"name": "rodent-classifier", "version": "0.1", "description": "..."},
      "detections": [
        {
          "detected_class": "animal",
          "confidence": 0.92,
          "bbox": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.5},
          "classifications": [
            {
              "kingdom": null,
              "phylum": null,
              "class_name": null,
              "order": null,
              "family": null,
              "genus": "Rattus",
              "species": "rattus",
              "common_name": "black rat",
              "confidence": 0.87
            }
          ]
        }
      ]
    },
    ...
  ]
}
```

| Field | Meaning |
| --- | --- |
| `detection_model`, `classification_model` | The `info` of the models that produced the result, from their configs. |
| `detected_class` | The detector's label (SpeciesNet: `animal`, `human` or `vehicle`), optionally renamed by the detector config's `label_map`. |
| `confidence` (detection) | Detector score, at least the detector's `conf_limit`. Detections are sorted by descending score. |
| `bbox` | Corners relative to the image size (0-1). |
| `classifications` | Candidates for the crop, most likely first: the classifier's classes (usually species) whose probability reaches its `conf_limit`. Model outputs with an identical taxonomy (all fields including `common_name`) are one class: their probabilities are summed before anything else, so each taxonomy appears at most once. If no single class reaches the limit, the probabilities are summed per genus and the genera whose sum reaches it are returned instead; if no genus does, the same is tried per family, order, class, phylum and kingdom, stopping at the first level with a result. Such an entry has the summed probability as its `confidence`, and `null` for all lower ranks and `common_name`. Probabilities and sums may lie up to a relative 1e-6 below `conf_limit` and still reach it (a float tolerance). Empty if nothing reaches the limit, and for detections that are not `animal` (e.g. `human`). |
| Taxonomy fields | Fields the classifier does not know are `null`. This includes `genus` for family- or order-level classes such as SpeciesNet's `rodent`. |

Only detections of class `animal` are classified. This mechanism is geared towards the SpeciesNet detector, which assigns these labels automatically; with another detector, use `label_map` to name the class of interest `animal`. Truncated images are analysed as far as they decode.

**Errors.** 422 for an invalid request, 503 if no session can be built, 500 if a model fails. The session is built before the request is validated: if it cannot be built, valid JSON that breaks the schema answers 503, too, and only malformed JSON still answers 422. Unreadable images are not errors: they are logged and left out of `results`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_paths": ["CAM01/CAM01_image_20260728T170840Z.jpg"]}'
```

### GET /api/v1/session

**Purpose.** Show which models are running, where they came from and how they are configured.

**Usage.** Call it without a body. If there is no session yet it is built first, so the call can take a while on a fresh server and can answer 503 (see [Sessions](#sessions)).

**Response.** When the session was built and one model card per model, detector first:

```json
{
  "created_at": "2026-11-18T12:00:00Z",
  "models": [
    {"role": "detector", "type": "SpeciesnetDetector", "info": {"name": "speciesnet-detector", "version": "v4.0.3b", "description": "..."},
     "source": "configs/speciesnet_detector.yaml", "conf_limit": 0.1, "weights": "kaggle:google/speciesnet/pyTorch/v4.0.3b/1",
     "card": "# speciesnet-detector\n\nVersion: v4.0.3b\n\n...\n\nWeights: kaggle:google/speciesnet/pyTorch/v4.0.3b/1\n",
     "labels": ["animal", "human", "vehicle"]},
    {"role": "classifier", "type": "SpeciesnetClassifier", "info": {"name": "speciesnet-classifier", "version": "v4.0.3a", "description": "..."},
     "source": "configs/speciesnet_classifier.yaml", "conf_limit": 0.05, "weights": "kaggle:google/speciesnet/pyTorch/v4.0.3a/1",
     "card": "# speciesnet-classifier\n\n...",
     "num_classes": 2498}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `created_at` | When the session was built (UTC). |
| `role` | `detector` or `classifier`. |
| `type` | The model class, e.g. `SpeciesnetDetector`. |
| `info` | Name, version and description of the model. |
| `source` | The deployment config file, or `request` for a config uploaded with `POST /session`. |
| `conf_limit` | The model's minimum confidence. |
| `weights` | The selected model path, the ONNX graph path within a local bundle, or `hf:<repo>/<file>[@<revision>]` for a Hub file. |
| `card` | The model card text: the bundle's `README.md` for ONNX models; for YOLO and SpeciesNet a short text generated from `info` and `weights`. |
| `labels` | Detector cards only: the labels the detector returns (after `label_map`). |
| `num_classes` | Classifier cards only: the number of model outputs; outputs with an identical taxonomy are counted separately. |

```bash
curl http://127.0.0.1:8000/api/v1/session
```

### POST /api/v1/session

**Purpose.** Build a new session and replace the running one, to reload the models or switch to other models without restarting the server.

**Usage.** The body is optional. It may hold deployment configs (the YAML keys of [Model deployments](#model-deployments), written as JSON objects) for `detector` and/or `classifier`. A role without an uploaded config is built from the config file named by its environment variable, which is re-read from disk. Without a body, both roles are re-read from their files, so this call also picks up edited config files.

**Request.** Both keys are optional, and no other key is allowed. This example selects an ONNX classifier at a pinned Hugging Face Hub commit and keeps the configured detector:

```json
{
  "classifier": {
    "type": "OnnxClassifier",
    "hf_repo": "org/rodent-classifier",
    "hf_revision": "0123456789abcdef0123456789abcdef01234567",
    "conf_limit": 0.25
  }
}
```

Paths in an uploaded config (`bundle_path`, `model_path`) refer to the server's file system.

**Response.** The new session's model cards, in the format of [`GET /api/v1/session`](#get-apiv1session).

**Errors.** The new session is fully built before it replaces the old one, so after any error the old session keeps running.

| Status | Cause |
| --- | --- |
| 422 | A config is missing or invalid, including a detector whose output labels (after `label_map`) lack `animal`: only `animal` detections are classified, so the error names the detector's labels. `detail` is a message for config errors, and FastAPI's list of validation errors for a malformed body (e.g. an unknown role). |
| 502 | A model download failed, from the Hugging Face Hub (`hf_repo`: ONNX bundle or YOLO weights) or inside the SpeciesNet SDK (Kaggle, GitHub, `hf:` model ids; this includes a remote id that does not exist). |

```bash
# reload both models from their config files
curl -X POST http://127.0.0.1:8000/api/v1/session

# switch the classifier
curl -X POST http://127.0.0.1:8000/api/v1/session \
  -H "Content-Type: application/json" \
  -d '{"classifier": {"type": "YoloClassifier", "info": {"name": "c", "version": "1"}, "model_path": "/models/cls.pt", "conf_limit": 0.25, "preprocessing": {}, "classes": [{"genus": "Rattus", "species": "norvegicus"}]}}'
```

### GET /health

**Purpose.** Liveness check for load balancers and container health checks.

**Usage.** Returns immediately and does not build or touch the session, so it answers `ok` even when the models are not configured.

**Response.**

```json
{"status": "ok"}
```

### GET / (service info)

**Purpose.** Tell a human or a script what the service is.

**Response.**

```json
{"service": "ml-pipeline", "docs": "/docs", "health": "/health"}
```

## Sessions

### What a session is

The running detector and classifier form the **session**. It is the only state the service keeps. Besides the two loaded models it records the configs they were built from (and whether each came from a file or from a request) and the time of creation. Everything that needs a model (`/analyze` and `GET /api/v1/session`) uses the current session.

A session is immutable: it is replaced as a whole, never changed in place.

### Lifecycle and behaviour

- **Configuration.** The model configs are YAML files named by the environment variables `DETECTOR_CONFIG` and `CLASSIFIER_CONFIG` (an empty value counts as unset). The service reads the process environment only; it does not load `.env` files. Load one yourself, e.g. `docker run --env-file .env ...` or `set -a; . ./.env; set +a`. [`.env.example`](.env.example) points at the baseline configs.
- **Lazy build.** The server starts without models. The session is built on the first request that needs it and reused afterwards. That first request loads the models, and downloads them if necessary, before it answers.
- **Build failure.** If the session cannot be built (setting unset, config file unreadable or invalid, model download failure), `GET /api/v1/session` and `POST /api/v1/analyze` answer **503** with the reason. Nothing is cached: the next request tries again, so fixing the config file or the network is enough (but see the second known limitation below).
  Known limitations:
  - A network failure during an Xet-backed Hugging Face file transfer (SpeciesNet `hf:` ids and `hf_repo`) is reported as a config error (422 on `POST /session`) instead of a download failure (502).
  - The SpeciesNet SDK writes the MegaDetector weights from GitHub straight to their final file. If that download is interrupted, the partial file is reused and later builds fail (422 or 500) although the network is back. To recover, delete `https___github.com_agentmorris_MegaDetector_releases_download_v5.0_md_v5a.0.1.pt` (the URL from `info.json` as a file name) from the model folder in the download cache (in Docker under `/models/cache/kagglehub` for `kaggle:` ids). The detector and the classifier model each have their own folder and copy.
- **Replacement.** `POST /api/v1/session` builds a new session next to the running one. Only when both models are built does it replace the old session. A failed build (422 or 502) leaves the old session untouched.
- **Restart.** A restarted server has no session until the first request builds one from the environment. Sessions created with uploaded configs are not persisted.
- **Concurrency.** There is no locking: the service is built for one client that sends requests one at a time.

### Querying and replacing the session

| Goal | Call |
| --- | --- |
| See the running models and when they were built | [`GET /api/v1/session`](#get-apiv1session) |
| Reload both models from their config files | [`POST /api/v1/session`](#post-apiv1session) without a body |
| Switch one or both models without a config file | [`POST /api/v1/session`](#post-apiv1session) with a `detector` and/or `classifier` config |
| Check that the server is up | [`GET /health`](#get-health) |

### Security

Model configs choose the artifacts the server loads. Some backends deserialize pickled checkpoints, which can run code when loaded. Use trusted model sources and restrict the session endpoint to trusted clients. The service has no authentication of its own; run it on a trusted network or behind a reverse proxy that restricts `POST /api/v1/session`.

In Docker, the container can modify everything in the writable `/models` mount (configs, bundles, weights, caches) and such changes persist; a malicious pickled checkpoint, for example, can rewrite them. Anyone with write access to `/models` controls what the server loads, so treat that access like access to the session endpoint. A Hub login inside the container would also store its token under `HF_HOME` in this volume.

## Model deployments

A deployment config says which model class to run and where its weights come from. For each role (detector, classifier) one config file is named by `DETECTOR_CONFIG` or `CLASSIFIER_CONFIG`, or one JSON object is uploaded with `POST /api/v1/session`. The two formats have the same keys.

### Deployment configs

The key `type` selects the model class. All other keys are settings of that class: unknown or missing keys and invalid values are errors. A config is validated as a whole when it is parsed, and both configs of a session are parsed before any model is loaded, so these errors surface before any download. Only checks that need the loaded model (such as `label_map` keys, the class count of YOLO weights or the SpeciesNet model type) come later.

| `type` | Role | Backend | Weights from |
| --- | --- | --- | --- |
| `OnnxDetector` | detector | CPU ONNX Runtime, versioned bundle | local bundle directory or pinned Hugging Face Hub commit |
| `OnnxClassifier` | classifier | CPU ONNX Runtime, versioned bundle | local bundle directory or pinned Hugging Face Hub commit |
| `SpeciesnetDetector` | detector | SpeciesNet SDK (MegaDetector) | local folder, `kaggle:` or `hf:` id |
| `SpeciesnetClassifier` | classifier | SpeciesNet SDK (crop classifier) | local folder, `kaggle:` or `hf:` id |
| `YoloDetector` | detector | ultralytics | local weights file, ultralytics asset name or Hub file |
| `YoloClassifier` | classifier | ultralytics | local weights file, ultralytics asset name or Hub file |

Keys shared by all types, with their meaning:

| Key | Applies to | Meaning |
| --- | --- | --- |
| `info` | SpeciesNet, YOLO (ONNX takes it from the bundle) | `name` (required), `version` and `description`, no other keys; reported as `detection_model` / `classification_model` in analysis results. |
| `conf_limit` | all | A number (not a string or boolean): the minimum confidence in [0, 1] of returned boxes or classifications (classifications with a relative float tolerance of 1e-6). `SpeciesnetDetector` requires [0.01, 1]. |
| `label_map` | detectors, optional | Renames model labels, e.g. `{rodent: animal}`; non-empty strings to non-empty strings. Its keys must be labels the model emits. Applied before the service picks `animal` detections for classification. |
| `preprocessing` | SpeciesNet, YOLO (ONNX takes it from the bundle) | Required, may be empty. A mapping of torchvision v2 transform names to keyword arguments, in application order, e.g. `{resize: {size: [448, 448]}}`. Names ignore case and underscores, and `dtype` and `interpolation` strings stand for the torch dtype and interpolation mode (as in [ONNX bundles](#onnx-deployment)); unknown names are rejected when the config is parsed, bad arguments when the model is built. Must be empty for SpeciesNet, which preprocesses images itself. |
| `classes` | `YoloClassifier` | One taxonomy entry per model output, in output order. ONNX takes the classes from the bundle and SpeciesNet from the model's label file. |

### ONNX deployment

Use `OnnxDetector` or `OnnxClassifier` for models exported to ONNX. The model is shipped as a **bundle**: a directory (or Hub repository) with a manifest that declares everything the service needs to know about the graph. Identity, class list and preprocessing come from the manifest, so the deployment config only says where the bundle is.

**Deployment config keys**

| Key | Required | Meaning |
| --- | --- | --- |
| `type` | yes | `OnnxDetector` or `OnnxClassifier`. |
| `bundle_path` | one of `bundle_path` / `hf_repo` | Local bundle directory. A file that resolves outside it (e.g. through a symlink) is rejected. |
| `hf_repo` | one of `bundle_path` / `hf_repo` | Hugging Face Hub repository with the bundle files. |
| `hf_revision` | with `hf_repo` | Full 40-character commit hash. Branches and tags are rejected, so a deployment is reproducible. All bundle files are fetched at that commit. |
| `conf_limit` | yes | Minimum confidence, in [0, 1]. |
| `label_map` | detectors, optional | See [Deployment configs](#deployment-configs). |

A local detector deployment file:

```yaml
type: OnnxDetector
bundle_path: /models/animal-detector
conf_limit: 0.25
label_map: {rodent: animal}
```

A Hub classifier deployment file:

```yaml
type: OnnxClassifier
hf_repo: org/rodent-classifier
hf_revision: 0123456789abcdef0123456789abcdef01234567
conf_limit: 0.25
```

**Bundle layout.** Each bundle has three files:

- `config.yaml` — The versioned manifest containing the model identity, ONNX graph path, opsets, tensors, class order, and preprocessing.
- The `.onnx` file named by `model_file` — A path relative to the bundle root. Use a self-contained graph with standard ONNX operators and tensor data embedded in the graph. External tensor data files, custom operators and model-local functions are rejected.
- `README.md` — The bundle's model card. Record the model version, provenance, evaluation results, intended use, and out-of-scope use here, including any calibration the graph contains. The service does not parse it; it returns the text as `card` in the session endpoints.

**Manifest schema (version 1).** The manifest is validated strictly: unknown keys are errors.

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer, must be `1` | Version of this contract. `1` is currently the only version; any future change of the format becomes version 2, and so on. |
| `role` | `classifier` or `detector` | Must match the deployment's `type`. |
| `info` | mapping | `name` and `version` (both non-empty strings; quote numeric versions such as `"0.2"`) and an optional `description`. Reported in analysis results and the model card. |
| `model_file` | string | Path of the graph relative to the bundle root: a POSIX path to a `.onnx` file, not absolute, without `..`. |
| `opsets` | mapping `{ai.onnx: <int>}` | Must equal the opset imports of the graph exactly. |
| `input` | mapping `name`, `dtype`, `shape` | The graph's single input. `dtype` is `float32`; `shape` is `[1 or null, 3, H, W]`. Use `null` for a dynamic dimension. |
| `output` | mapping `name`, `dtype`, `shape`, `score_semantics`, detector only: `box_coordinates` | The graph's single output. `dtype` is `float32`, `score_semantics` is `probabilities`. `box_coordinates` is `relative` or `input_pixels` (see *Detector* below); it is required for detectors, without a default, and not allowed for classifiers. The shape depends on the role (below). |
| `classes` | non-empty list | Classifier: taxonomy entries in output order. Detector: label strings, indexed by the class column of the output. |
| `preprocessing` | non-empty list | Ordered torchvision v2 transforms. Each entry has a `name` (matched ignoring case and underscores, so `to_dtype` is `ToDtype`) and optional positional `args` and named `kwargs`. |

Session building checks the graph against the manifest: the opsets, the single input and output tensor (name, dtype and shape) and that the preprocessing can be built. The service also checks the dtype and shape of the tensors during inference for each image.

*Classifier.* `classes` is a list of taxonomy entries with the optional string keys `kingdom`, `phylum`, `class_name`, `order`, `family`, `genus`, `species` and `common_name` (no other keys). The output shape is `[1 or null, C]` with `C` equal to the number of entries. The graph returns a float32 vector of class probabilities, one per entry, in that order. The probabilities sum to 1 and are used directly: the service does not apply a softmax.

*Taxonomy gaps.* In every classifier taxonomy (this list, `YoloClassifier`'s `classes` and SpeciesNet's label file), the known ranks of an entry, from `kingdom` down to `species`, must be contiguous. An unknown rank between two known ones (e.g. `class_name` and `genus` without `order` and `family`) is a config error and the classifier is not built. Ranks above the highest or below the deepest known rank may be left out, and an entry may have no rank at all; `common_name` is not a rank. Empty or whitespace-only names are rejected; an unknown name is `null` or missing.

*Rollup nodes.* When the [`classifications`](#post-apiv1analyze) are rolled up, a node is identified by its whole rank path down to its level, so `{genus: Rattus}` and `{family: Muridae, genus: Rattus}` do not merge at genus level. Classes without any rank are never summed, and a family-level class joins its relatives only from family level upward.

```yaml
schema_version: 1
role: classifier
info:
  name: rodent-classifier
  version: "0.2"
  description: Rodent species classifier
model_file: model.onnx
opsets: {ai.onnx: 18}
input: {name: images, dtype: float32, shape: [1, 3, 448, 448]}
output:
  name: output0
  dtype: float32
  shape: [1, 2]
  score_semantics: probabilities
classes:
  - {genus: Rattus, species: rattus, common_name: black rat}
  - {genus: Rattus, species: norvegicus, common_name: brown rat}
preprocessing:
  - name: PILToTensor
  - name: ToDtype
    args: [float32]
    kwargs: {scale: true}
  - name: Resize
    args: [[448, 448]]
    kwargs: {interpolation: bilinear, antialias: true}
```

*Detector.* `classes` is a list of distinct, non-empty label strings. The output shape is `[1 or null, K, 6]`. The graph returns decoded rows `(x1, y1, x2, y2, score, class_index)` in float32:

- `output.box_coordinates` names the units of the corners. In both, `x1 <= x2` and `y1 <= y2`, and NaN is an error.
  - `relative`: corners are relative to the original image, so the preprocessing and the graph must preserve or account for its geometry. They must lie between 0 and 1; a corner outside this range is an error.
  - `input_pixels`: corners are pixels of the tensor fed to the graph, as Ultralytics ONNX exports return them. The service divides x by the width and y by the height of that tensor and clips the result to [0, 1], since raw exports may place a corner just outside the input. The order of the corners is checked before clipping. The preprocessing must not crop, pad or flip the image, as the service does not undo this.
- Scores lie between 0 and 1. Rows with score 0 are padding. Corners and class indices are only checked in rows that are not padding and reach `conf_limit`.
- `class_index` is an integer index into `classes`.
- The service filters rows by `conf_limit`, ranks them by score, and applies the deployment's optional `label_map`.

```yaml
schema_version: 1
role: detector
info:
  name: animal-detector
  version: "1.0"
model_file: detector.onnx
opsets: {ai.onnx: 18}
input: {name: images, dtype: float32, shape: [1, 3, 640, 640]}
output:
  name: detections
  dtype: float32
  shape: [1, null, 6]
  score_semantics: probabilities
  box_coordinates: input_pixels   # or relative
classes: [animal, human, vehicle]
preprocessing:
  - name: PILToTensor
  - name: ToDtype
    args: [float32]
    kwargs: {scale: true}
  - name: Resize
    args: [[640, 640]]
    kwargs: {antialias: true}
```

**Preprocessing.** The list holds public torchvision v2 transform names with arguments that YAML can express. Names ignore case and underscores; private names and the `Transform` base class are rejected. Torch dtypes (`dtype: float32`) and interpolation modes (`interpolation: bilinear`) are written as strings, whether passed in `args` or `kwargs`. The YOLO `preprocessing` key resolves names and strings the same way. The example converts an RGB image to a scaled float32 tensor and resizes it. Match the deterministic preprocessing used during training, including the operation order and interpolation. The service runs the graph on one image at a time; the tensor gets a leading dimension of size 1 because ONNX models expect one.

**Calibration.** If a model is calibrated (e.g. temperature scaling), the calibration must be part of the exported graph: classifier probabilities are used exactly as the graph outputs them. The manifest has no calibration key; describe the method in the bundle's model card (`README.md`).

**Using a bundle.**

1. Export the model to ONNX with the opset and tensor names you declare. Embed all weights in the single `.onnx` file.
2. Write `config.yaml` and the model card `README.md` next to it.
3. Put the directory on the server and point `bundle_path` at it, or push it to a Hugging Face Hub repository and use `hf_repo` with the full commit hash as `hf_revision`.
4. Start the service, or call [`POST /api/v1/session`](#post-apiv1session). A bad manifest or a graph that does not match it is reported as a config error (503 on the first request, 422 on `POST /session`).

### SpeciesNet deployment

`SpeciesnetDetector` and `SpeciesnetClassifier` wrap the SpeciesNet SDK components and keep the SDK's own preprocessing.

```yaml
type: SpeciesnetClassifier
info:
  name: speciesnet-classifier
  version: v4.0.3a
  description: SpeciesNet v4.0.3a crop classifier
model_path: kaggle:google/speciesnet/pyTorch/v4.0.3a/1   # optional, this is the default
conf_limit: 0.05                                         # [0, 1]; SpeciesnetDetector requires [0.01, 1]
preprocessing: {}                                        # required, must be empty
```

| Key | Meaning |
| --- | --- |
| `type`, `info`, `conf_limit`, `preprocessing` | As in [Deployment configs](#deployment-configs). `preprocessing` must be present and empty. |
| `model_path` | Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an `hf:` id; the SDK downloads and caches remote models. Defaults to `kaggle:google/speciesnet/pyTorch/v4.0.3b/1` for the detector and `kaggle:google/speciesnet/pyTorch/v4.0.3a/1` for the classifier. |
| `label_map` | Detector only, optional. |
| `hf_repo`, `hf_filename`, `hf_revision` | Not supported: they fetch a single file, but a SpeciesNet model is a folder. Use an `hf:` id as `model_path`. |

- **Detector.** Uses SpeciesNet's detector (MegaDetector v5a). It returns the labels `animal`, `human` and `vehicle`, all boxes above `conf_limit`.
- **Classifier.** Runs SpeciesNet's crop classifier on each crop; only crop classifiers (`always_crop` models) are accepted. It has no `classes` key: the taxonomy comes from the model's label file. Its probabilities are the raw classifier output, without SpeciesNet's geofencing and SpeciesNet-style taxonomic rollup; only the service's simple rollup applies to the `classifications` (see [`POST /api/v1/analyze`](#post-apiv1analyze)). A few model outputs share a taxonomy (their label lines differ only in SpeciesNet's internal id); their probabilities are summed into one classification.
- **Downloads.** Both models also fetch the MegaDetector v5a weights from GitHub on first use, as listed in their `info.json`.

### YOLO deployment

`YoloDetector` and `YoloClassifier` run ultralytics weights.

```yaml
type: YoloClassifier
info:
  name: rodent-classifier
  version: "0.1"
  description: Rodent species classifier
model_path: /models/rodent-cls.pt   # local weights; or hf_repo + hf_filename (+ hf_revision)
conf_limit: 0.25                    # [0, 1]
preprocessing: {}                   # required; e.g. {resize: {size: [448, 448]}}
classes:                            # classifiers: one taxonomy entry per model output, in order
  - {genus: Rattus, species: norvegicus, common_name: brown rat}
# label_map: {cat: animal}          # detectors, optional
```

| Key | Meaning |
| --- | --- |
| `type`, `info`, `conf_limit`, `preprocessing`, `label_map` | As in [Deployment configs](#deployment-configs). |
| `model_path` | Weights file. A relative path resolves against the server's working directory. May also be an ultralytics asset name such as `yolo26n.pt`, which ultralytics downloads. |
| `hf_repo`, `hf_filename`, `hf_revision` | Instead of `model_path`: a file on the Hugging Face Hub (`hf_revision` optional). Give exactly one weights source. |
| `classes` | `YoloClassifier` only: one taxonomy entry per model output, in order, with the keys and the gap rule listed for the [ONNX classifier](#onnx-deployment). The count must equal the model's number of classes. |

The weights must match the role: detector weights for `YoloDetector`, classifier weights for `YoloClassifier`. A detector's labels are the class names stored in the weights. The preprocessing must keep a PIL image, because ultralytics letterboxes and normalises images itself.

### Baseline configs

`configs/speciesnet_detector.yaml` (SpeciesNet v4.0.3b detector) and `configs/speciesnet_classifier.yaml` (SpeciesNet v4.0.3a crop classifier) form a validation baseline. The SDK downloads both models from Kaggle (and the MegaDetector weights from GitHub) on first use.

## Docker

### Image

The [Dockerfile](Dockerfile) builds on `python:3.13-slim`. It copies `pyproject.toml`, `src/` and `configs/` into `/app` and installs the project with `pip install .`. Dependency versions are resolved when the image is built, not pinned. `torch` and `torchvision` come from the CPU-only PyTorch index, and the image adds the system libraries that the OpenCV build required by ultralytics and by SpeciesNet's dependencies (yolov5 and sahi) needs. The image contains no model weights and no images: models are downloaded on first use or copied in. It declares one volume, `/models`, for uploaded bundles and weights and for the download caches. `HF_HOME=/models/cache/huggingface` and `KAGGLEHUB_CACHE=/models/cache/kagglehub` point the Hugging Face and Kaggle caches into it. It sets `YOLO_AUTOINSTALL=false`, so ultralytics does not install missing packages at runtime; local runs keep ultralytics' default (auto-install on) unless you set that variable. It exposes port 8000 and starts `python -m ml_pipeline.main`.

```bash
docker build -t sentinel-rat-ml-pipeline .
```

### Configuration

The container is configured through environment variables and volumes.

| Setting | How | Meaning |
| --- | --- | --- |
| `DETECTOR_CONFIG`, `CLASSIFIER_CONFIG` | `--env-file .env` or `-e` | Paths **inside the container** of the model config files. Relative paths resolve against the working directory `/app`, so `configs/speciesnet_detector.yaml` selects the baseline config built into the image. |
| `WATCH_FOLDER_DOCKER` | `-e` | Folder inside the container that request image paths are relative to (default `/data/images`). Mount the images there. |
| `ML_PIPELINE_PORT` | `-e` | Port the server listens on (default `8000`). If you change it, map that port with `-p`. |
| Images | `-v <host dir>:/data/images:ro` | Mount the image folder read-only at `WATCH_FOLDER_DOCKER`. Clients send paths relative to it. |
| Models | `-v <host dir or volume>:/models` | Writable (see [Security](#security)). Holds config files, ONNX bundles, YOLO weights files and local model folders, and the download caches (`cache/huggingface`, `cache/kagglehub`). Use container paths such as `/models/<name>` in the config files. Without a mount, Docker creates an anonymous volume here (see [Adding a model on the server](#adding-a-model-on-the-server)). |

The service does not read `.env` files itself; `--env-file` passes the variables to the container. YOLO asset names such as `yolo26n.pt` are downloaded into the working directory `/app`, which is lost with the container, so name a weights file under `/models` for production use.

### Example: run the baseline models in Docker

This runs the SpeciesNet baseline against a folder of camera-trap images. [`.env.example`](.env.example) holds the two settings:

```bash
cp .env.example .env     # DETECTOR_CONFIG=configs/speciesnet_detector.yaml
                         # CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml

docker build -t sentinel-rat-ml-pipeline .

docker run -d --name sentinel-rat \
  -p 8000:8000 \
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

### Example: run a local ONNX bundle in Docker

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
  -p 8000:8000 \
  -e DETECTOR_CONFIG=/models/detector.yaml \
  -e CLASSIFIER_CONFIG=/models/classifier.yaml \
  -v "$PWD/models":/models \
  -v /data/camera-traps:/data/images:ro \
  sentinel-rat-ml-pipeline

curl http://127.0.0.1:8000/api/v1/session    # the cards show source and weights of the bundles
```

After editing a bundle or a config file, reload the models without restarting the container: `curl -X POST http://127.0.0.1:8000/api/v1/session`.

### Example: Docker Compose

```yaml
services:
  ml-pipeline:
    image: sentinel-rat-ml-pipeline
    build: .
    ports:
      - "8000:8000"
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

### Adding a model on the server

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
- Models in an old `sentinel-rat-cache` volume (mounted at `/root/.cache`) are downloaded once more.

## For developers

### Setup and tests

Use Python 3.13 or later and `uv`. From the repository root, install the development dependencies:

```bash
uv sync --extra dev
```

Run the suite with line or branch coverage:

```bash
uv run pytest --cov=ml_pipeline --cov-report=term-missing
uv run pytest --cov=ml_pipeline --cov-report=term-missing --cov-branch
```

Check the layer contracts declared in `pyproject.toml` with `pre-commit run import-linter --all-files`.

The YOLO tests download two small pretrained models into the pytest cache on first use. To include real SpeciesNet inference tests, run `RUN_SPECIESNET_INTEGRATION=1 uv run pytest`. The session, service and API tests use the tiny models of a test-only backend (`tests/support/tiny_models.py`), so apart from the test of a failing Hub download, which uses the YOLO weights, they need no downloads. The ONNX tests use tiny bundles generated locally (by the `onnx_bundles` fixture in `tests/conftest.py`).

The end-to-end tests in `tests/e2e/` build the Docker image, run it and drive the service over HTTP: `RUN_E2E=1 uv run pytest tests/e2e`. They need Docker and are skipped without `RUN_E2E=1`. Containers are driven through the Docker SDK for Python, while the image is built with the `docker` command line, so both a Docker daemon and the CLI are needed: the SDK has no BuildKit support ([docker/docker-py#2230](https://github.com/docker/docker-py/issues/2230)) and would build with Docker's deprecated classic builder. The first run downloads about 1 GB of models, plus a test classifier of about 40 MB from Hugging Face, into the volume `sentinel-rat-e2e-models`, which is kept for later runs, as is the image `sentinel-rat-ml-pipeline:e2e`. The stock YOLO weights are downloaded into the container on every run (not into the volume), so the YOLO tests need network access each time.

See [AGENTS.md](AGENTS.md) for the coding guidelines and the test-driven implementation and review workflow.

### Modules

The code lives in `src/ml_pipeline/`. Dependencies point downwards: the API calls the `analysis` and `session` features and hands the session the lookup of the model registry, the registry names the backends, and features and backends depend only on `core` (and their own package).

| Module | Purpose |
| --- | --- |
| `main.py` | `create_app(settings)` creates the FastAPI app, mounts the router under `/api/v1`, defines `/health` and `/`, and keeps the settings and the running session in `app.state`. The module-level `app` is created from the environment; `main()` starts Uvicorn with it. |
| `config.py` | `Settings` class (pydantic-settings, no module-level instance): `ML_PIPELINE_PORT`, `DETECTOR_CONFIG`, `CLASSIFIER_CONFIG`, `WATCH_FOLDER_DOCKER`, read from the process environment. |
| `api/schemas.py` | Request schemas of the API (`AnalyzeRequest`, `SessionRequest`). |
| `api/routes.py` | The HTTP endpoints. Reads the settings from `app.state.settings`, chooses between an uploaded config and the env config file per role, resolves the current session (`get_session`, built lazily on first use) and translates build errors into 503, 422 and 502 responses. |
| `analysis/pipeline.py` | `analyze_images(paths, detector, classifier, watch_folder)`: per image load, detect, crop every `animal` detection, classify the crop. Logs and skips images that cannot be loaded. |
| `analysis/images.py` | Loads an image from the watch folder (rejecting paths that leave it) as RGB with EXIF orientation applied, accepting truncated files, and cuts the crop of a relative bounding box. |
| `analysis/schemas.py` | Response schemas of `/analyze` (`AnalyzeResponse`, `ImageResult`). |
| `session/session.py` | `Session` (the running detector and classifier, their configs and creation time), `ConfigSource` (a config mapping and its source) and `build_session(detector, classifier, lookup)`, where `lookup` names the model type of a config mapping. The roles of both types are checked before a backend is imported and both configs are parsed before a model is loaded. A session needs a detector that can output `animal`. |
| `session/schemas.py` | Response schemas of the session endpoints (`SessionInfo`, `DetectorCard`, `ClassifierCard`). |
| `registry.py` | `ModelRegistry`: the static table from the config key `type` to a `ModelType`; `lookup` imports no backend. |
| `backends/yolo.py` | The Ultralytics YOLO detector and classifier and their config classes. |
| `backends/speciesnet.py` | The SpeciesNet detector and classifier, their config classes and the parsing of SpeciesNet's label lines. |
| `backends/onnx/models.py` | The ONNX detector and classifier and their config classes. Importing it loads ONNX Runtime, which initializes native code, so the registry imports it only when an ONNX model is selected. |
| `backends/onnx/manifest.py` | The records of the serving manifest (`config.yaml`) of an ONNX bundle. |
| `backends/onnx/bundle.py` | Reads and validates a versioned ONNX bundle (manifest, graph, model card) from a local directory or a pinned Hugging Face Hub commit. |
| `backends/onnx/runtime.py` | `OnnxRunner`: checks the graph against its manifest, builds the preprocessing pipeline and runs one CPU ONNX Runtime session. |
| `core/types.py` | Domain types shared by models, analysis and session: `Detection`, `Classification`, `Taxon`, `Taxonomy` (a classifier's non-empty, gap-free list of taxa), `BoundingBox`, `ModelInfo`, `ModelMeta` (info, confidence limit, weights and card of a running model), `CLASSIFIED_LABEL` (`animal`) and `DEVICE` (`cpu`). |
| `core/config.py` | `read_config` (reads a YAML config file) and the bases of the model configs, validated once when parsed: `ModelConfig` (`type`, `conf_limit`), `DetectorConfig` (+ `label_map`), `ClassifierConfig` and `InfoConfig` (the `info` node). Unknown keys are errors. |
| `core/detector.py` | `Detector`: the detector abstraction. Its `predict` checks the image, calls the backend's `_raw_boxes` and applies the confidence limit, the stable descending sort and the label map. |
| `core/classifier.py` | `Classifier`: the classifier abstraction. Its `predict` checks the image, calls the backend's `_probabilities`, sums the outputs naming the same taxon and then returns the taxa at or above the confidence limit or, if none, the rolled-up taxa. |
| `core/image_check.py` | `require_rgb_image`: the input check shared by both `predict` methods. |
| `core/model_type.py` | `ModelType`: module, class name and role of a model type; `load` imports the module and returns the class. |
| `core/transforms.py` | torchvision v2 pipelines from config values, shared by YOLO and ONNX: `resolve_transform` (name matching) and `build_pipeline` (argument decoding and construction). |
| `core/weights.py` | The YOLO and SpeciesNet weights: their config keys (`WeightsFileConfig`), `resolve_weights` (local path or Hub download) and `make_meta`. |
| `core/errors.py` | `WeightsDownloadError` (model artifacts could not be downloaded), shared by the model loaders and the API. |
| `core/hub.py` | `download`: fetches one file from the Hugging Face Hub and turns download failures into `WeightsDownloadError`. |
| `core/rollup.py` | `TaxonomyRollup`: sums class probabilities per higher taxon of a `Taxonomy` when no single class reaches the classifier's `conf_limit`. |

Outside the package, `configs/` holds the baseline model configs, `tests/` the unit, property-based and integration tests, and the [Dockerfile](Dockerfile) builds the container.

#### Module dependencies

An arrow points from a module to a module it imports. Each package (and each backend) has its own colour, and an arrow has the colour of the module it starts from.

```mermaid
flowchart TD
    subgraph app["Application"]
        main["main.py"]
        config["config.py"]
    end
    subgraph api["api/"]
        routes["routes.py"]
        api_schemas["schemas.py"]
    end
    subgraph analysis["analysis/"]
        pipeline["pipeline.py"]
        images["images.py"]
        analysis_schemas["schemas.py"]
    end
    subgraph session_pkg["session/"]
        session["session.py"]
        session_schemas["schemas.py"]
    end
    registry["registry.py"]
    subgraph backends["backends/"]
        yolo["yolo.py"]
        speciesnet["speciesnet.py"]
        subgraph onnx["onnx/"]
            onnx_models["models.py"]
            onnx_bundle["bundle.py"]
            onnx_manifest["manifest.py"]
            onnx_runtime["runtime.py"]
        end
    end
    subgraph core["core/"]
        types["types.py"]
        model_config["config.py"]
        detector["detector.py"]
        classifier["classifier.py"]
        image_check["image_check.py"]
        errors["errors.py"]
        hub["hub.py"]
        rollup["rollup.py"]
        model_type["model_type.py"]
        transforms["transforms.py"]
        weights["weights.py"]
    end

    main --> routes
    main --> config
    routes --> pipeline
    routes --> session
    routes --> api_schemas
    routes --> errors
    routes --> analysis_schemas
    routes --> session_schemas
    pipeline --> images
    pipeline --> analysis_schemas
    pipeline --> types
    pipeline --> detector
    pipeline --> classifier
    images --> types
    routes --> registry
    session --> model_type
    session --> model_config
    session --> detector
    session --> classifier
    session --> session_schemas
    session --> types
    analysis_schemas --> types
    session_schemas --> types
    model_config --> types
    detector --> types
    detector --> image_check
    classifier --> rollup
    classifier --> types
    classifier --> image_check
    rollup --> types
    hub --> errors
    model_type --> detector
    model_type --> classifier
    weights --> hub
    weights --> model_config
    weights --> types
    registry --> model_type
    registry --> detector
    registry --> classifier
    registry -. "loaded lazily" .-> yolo
    registry -. "loaded lazily" .-> speciesnet
    registry -. "loaded lazily" .-> onnx_models
    yolo --> detector
    yolo --> classifier
    yolo --> model_config
    yolo --> types
    yolo --> transforms
    yolo --> weights
    speciesnet --> detector
    speciesnet --> classifier
    speciesnet --> model_config
    speciesnet --> types
    speciesnet --> weights
    onnx_models --> detector
    onnx_models --> classifier
    onnx_models --> model_config
    onnx_models --> types
    onnx_models --> onnx_bundle
    onnx_models --> onnx_runtime
    onnx_bundle --> onnx_manifest
    onnx_bundle --> hub
    onnx_runtime --> onnx_manifest
    onnx_runtime --> transforms
    onnx_manifest --> model_config
    onnx_manifest --> types

    %% box colour = package; arrow colour = the importing module's package
    classDef c_app fill:#efe0d3,stroke:#92400e,stroke-width:2px,color:#111827
    class main,config c_app
    classDef c_api fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#111827
    class routes,api_schemas c_api
    classDef c_analysis fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#111827
    class pipeline,images,analysis_schemas c_analysis
    classDef c_session fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#111827
    class session,session_schemas c_session
    classDef c_registry fill:#fce7f3,stroke:#ec4899,stroke-width:2px,color:#111827
    class registry c_registry
    classDef c_yolo fill:#ffedd5,stroke:#f97316,stroke-width:2px,color:#111827
    class yolo c_yolo
    classDef c_speciesnet fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#111827
    class speciesnet c_speciesnet
    classDef c_onnx fill:#cffafe,stroke:#0891b2,stroke-width:2px,color:#111827
    class onnx_models,onnx_bundle,onnx_manifest,onnx_runtime c_onnx
    classDef c_core fill:#e5e7eb,stroke:#6b7280,stroke-width:2px,color:#111827
    class types,model_config,detector,classifier,image_check,errors,hub,rollup,model_type,transforms,weights c_core

    %% linkStyle counts the arrows above from 0: renumber when adding or removing one
    linkStyle 0,1 stroke:#92400e,stroke-width:2px
    linkStyle 2,3,4,5,6,7,14 stroke:#2563eb,stroke-width:2px
    linkStyle 8,9,10,11,12,13,21 stroke:#16a34a,stroke-width:2px
    linkStyle 15,16,17,18,19,20,22 stroke:#9333ea,stroke-width:2px
    linkStyle 36,37,38,39,40,41 stroke:#ec4899,stroke-width:2px
    linkStyle 42,43,44,45,46,47 stroke:#f97316,stroke-width:2px
    linkStyle 48,49,50,51,52 stroke:#dc2626,stroke-width:2px
    linkStyle 53,54,55,56,57,58,59,60,61,62,63,64 stroke:#0891b2,stroke-width:2px
    linkStyle 23,24,25,26,27,28,29,30,31,32,33,34,35 stroke:#6b7280,stroke-width:2px
```

### Class diagrams

#### Model hierarchy

`Detector` and `Classifier` are the abstractions the session and the analysis depend on. Their `predict` checks the image, calls one abstract hook (`_raw_boxes` / `_probabilities`) and applies the shared postprocessing (confidence filter, stable sort, label map or taxonomy with its rollup). They know nothing about weights, loading or preprocessing: a backend's keyword-only constructor takes ready objects (a loaded model, a transform, an SDK component) and does the checks between them, and its `from_config` classmethod takes the parsed config, loads the artifacts and calls the constructor. A model type is chosen by the `type` key of its config: `ModelRegistry.lookup` names its module, class and role, `load` imports the class, its `Config` validates the mapping (see [Model configs](#model-configs)) and `from_config` builds the model. Code shared by the two roles of a backend is in private module functions of the backend; code shared between backends is in `core`.

```mermaid
classDiagram
    direction TB

    class ModelMeta {
        <<frozen dataclass>>
        +ModelInfo info
        +float conf_limit
        +str weights
        +str card
    }
    class Detector {
        <<abstract>>
        +ModelMeta meta
        +tuple labels
        +dict label_map
        +output_labels list
        +predict(image) list
        #_raw_boxes(image)*
    }
    class Classifier {
        <<abstract>>
        +ModelMeta meta
        +list classes
        +predict(image) list
        #_probabilities(image)*
    }
    class TaxonomyRollup {
        +apply(probabilities, conf_limit) list
    }
    class Taxonomy {
        +list root
    }

    class YoloDetector {
        +type Config$
        +from_config(config)$
    }
    class SpeciesnetDetector {
        +type Config$
        +from_config(config)$
    }
    class OnnxDetector {
        +type Config$
        +from_config(config)$
    }
    class YoloClassifier {
        +type Config$
        +from_config(config)$
    }
    class SpeciesnetClassifier {
        +type Config$
        +from_config(config)$
    }
    class OnnxClassifier {
        +type Config$
        +from_config(config)$
    }

    Detector --> ModelMeta
    Classifier --> ModelMeta
    Detector <|-- YoloDetector
    Detector <|-- SpeciesnetDetector
    Detector <|-- OnnxDetector
    Classifier <|-- YoloClassifier
    Classifier <|-- SpeciesnetClassifier
    Classifier <|-- OnnxClassifier
    Classifier *-- TaxonomyRollup
    Classifier ..> Taxonomy : built from
    TaxonomyRollup ..> Taxonomy : built from
```

#### Model configs

Every backend class has one config class, in its backend's module, on top of the bases in `core/config.py` and, for YOLO and SpeciesNet, `core/weights.py`. Private bases hold the keys and rules that the two roles of a backend share (and, for YOLO and SpeciesNet, `info` and the weights keys).

```mermaid
classDiagram
    direction TB

    class ModelConfig {
        +str type
        +float conf_limit
    }
    class DetectorConfig {
        +dict label_map
    }
    class ClassifierConfig
    class InfoConfig {
        +str name
        +str version
        +str description
    }
    class WeightsFileConfig {
        +InfoConfig info
        +model_path
        +hf_repo / hf_filename / hf_revision
    }
    class YoloConfig["_YoloConfig"] {
        +dict preprocessing
    }
    class SpeciesnetConfig["_SpeciesnetConfig"] {
        +dict preprocessing, must be empty
    }
    class OnnxConfig["_OnnxConfig"] {
        +bundle_path
        +hf_repo / hf_revision
    }
    class YoloClassifierConfig {
        +Taxonomy classes
    }

    ModelConfig <|-- DetectorConfig
    ModelConfig <|-- ClassifierConfig
    ModelConfig <|-- WeightsFileConfig
    ModelConfig <|-- OnnxConfig
    WeightsFileConfig <|-- YoloConfig
    WeightsFileConfig <|-- SpeciesnetConfig
    YoloConfig <|-- YoloDetectorConfig
    DetectorConfig <|-- YoloDetectorConfig
    YoloConfig <|-- YoloClassifierConfig
    ClassifierConfig <|-- YoloClassifierConfig
    SpeciesnetConfig <|-- SpeciesnetDetectorConfig
    DetectorConfig <|-- SpeciesnetDetectorConfig
    SpeciesnetConfig <|-- SpeciesnetClassifierConfig
    ClassifierConfig <|-- SpeciesnetClassifierConfig
    OnnxConfig <|-- OnnxDetectorConfig
    DetectorConfig <|-- OnnxDetectorConfig
    OnnxConfig <|-- OnnxClassifierConfig
    ClassifierConfig <|-- OnnxClassifierConfig
    WeightsFileConfig *-- InfoConfig
```

#### ONNX bundle

The ONNX adapters share one loading path (`backends/onnx/models.py`): the bundle is resolved and validated first, then the runner is built from its manifest.

```mermaid
classDiagram
    direction LR

    class OnnxBackends["OnnxDetector / OnnxClassifier"] {
        +from_config(config)$
    }
    class OnnxBundle {
        <<frozen dataclass>>
        +Manifest manifest
        +Path graph_path
        +str weights
        +str card
        +load(role, bundle_path, hf_repo, hf_revision)$ OnnxBundle
    }
    class BundleSource["_BundleSource"] {
        <<frozen dataclass>>
        +select(local, repo, revision)$ BundleSource
        +file(filename) Path
        +describe(filename) str
    }
    class Manifest {
        +int schema_version
        +str role
        +ModelInfo info
        +str model_file
        +dict opsets
        +input / output tensor specs
        +classes
        +preprocessing
    }
    class OnnxRunner {
        +Transform transform
        +run(image_tensor) Tensor
    }

    OnnxBackends ..> OnnxBundle : loads
    OnnxBackends ..> OnnxRunner : builds
    OnnxBundle *-- Manifest
    OnnxBundle ..> BundleSource : reads files via
    OnnxRunner ..> Manifest : validates graph against
```

#### Session and schemas

`analyze_images` is a plain function, so only the stateful `Session` appears here. The schemas are the API contract: `Session.info()` produces `SessionInfo`, and `analyze_images` produces `AnalyzeResponse`.

```mermaid
classDiagram
    direction LR

    class Settings {
        +int ML_PIPELINE_PORT
        +Path DETECTOR_CONFIG
        +Path CLASSIFIER_CONFIG
        +Path WATCH_FOLDER_DOCKER
    }
    class ConfigSource {
        <<frozen dataclass>>
        +dict values
        +str source
        +from_file(path)$ ConfigSource
        +from_request(values)$ ConfigSource
    }
    class Session {
        <<frozen dataclass>>
        +Detector detector
        +Classifier classifier
        +ConfigSource detector_config
        +ConfigSource classifier_config
        +datetime created_at
        +build(detector_config, classifier_config, lookup)$ Session
        +info() SessionInfo
    }

    class SessionRequest {
        +dict detector
        +dict classifier
    }
    class SessionInfo {
        +datetime created_at
        +list models
    }
    class ModelCard {
        +str type
        +ModelInfo info
        +str source
        +float conf_limit
        +str weights
        +str card
    }
    class DetectorCard {
        +list labels
    }
    class ClassifierCard {
        +int num_classes
    }

    class AnalyzeRequest {
        +list image_paths
    }
    class AnalyzeResponse {
        +list results
    }
    class ImageResult {
        +str image_path
        +ModelInfo detection_model
        +ModelInfo classification_model
    }
    class Detection {
        +str detected_class
        +float confidence
    }
    class BoundingBox {
        +float x_min, y_min, x_max, y_max
    }
    class Taxon
    class Classification {
        +float confidence
    }
    class ModelInfo {
        +str name
        +str version
        +str description
    }

    Session o-- ConfigSource
    Session ..> SessionInfo : info()
    SessionInfo *-- ModelCard
    ModelCard <|-- DetectorCard
    ModelCard <|-- ClassifierCard
    ModelCard o-- ModelInfo
    AnalyzeResponse *-- ImageResult
    ImageResult *-- Detection
    ImageResult o-- ModelInfo
    Detection *-- BoundingBox
    Detection *-- Classification
    Taxon <|-- Classification
```

### Flow of configuration and data

Configuration decides which models run; data (images) flows through them per request. The two meet in the **session**, which is the only state the service keeps.

```mermaid
flowchart TB
    subgraph inputs["Inputs"]
        env["Environment<br/>DETECTOR_CONFIG, CLASSIFIER_CONFIG,<br/>WATCH_FOLDER_DOCKER, ML_PIPELINE_PORT"]
        yaml["Model config files<br/>configs/*.yaml"]
        sessionBody["POST /api/v1/session body<br/>optional detector / classifier configs"]
        artifacts[("Model artifacts<br/>local files and folders, ONNX bundles,<br/>Hugging Face Hub, Kaggle, GitHub and hf: ids<br/>via the SpeciesNet SDK, ultralytics assets")]
        analyzeBody["POST /api/v1/analyze body<br/>relative image paths"]
        imageFiles[("Image files")]
    end

    subgraph configFlow["Configuration flow: building the session"]
        settings["Settings<br/>(app.state.settings)"]
        buildSession["routes helper<br/>uploaded config, else the file<br/>named by the role's env setting"]
        modelConfig["ConfigSource<br/>values + source"]
        sessionBuild["build_session / Session.build<br/>look up both types, check their roles,<br/>parse both configs,<br/>build the detector, check it outputs animal,<br/>build the classifier"]
        models["Detector + classifier<br/>(YOLO, SpeciesNet or ONNX)"]
        state[("app.state.session")]
    end

    subgraph dataFlow["Data flow: analysing a request"]
        analyze["analyze_images"]
        load["load_image<br/>RGB, EXIF orientation"]
        detect["detector.predict"]
        isAnimal{"detected_class<br/>== animal?"}
        cropStep["crop(image, bbox)"]
        classify["classifier.predict"]
        result["ImageResult<br/>detections, classifications"]
    end

    subgraph outputs["Endpoints and outputs"]
        sessionOut["GET and POST /api/v1/session<br/>model cards"]
        analyzeOut["POST /api/v1/analyze<br/>one result per image"]
        health["GET /health, GET /"]
        failures["Errors<br/>503 session not buildable<br/>422 invalid config or request<br/>502 model download failed"]
    end

    env --> settings
    settings --> buildSession
    yaml --> buildSession
    sessionBody --> buildSession
    buildSession --> modelConfig
    modelConfig --> sessionBuild
    artifacts --> sessionBuild
    sessionBuild --> models
    sessionBuild -. "build fails" .-> failures
    models --> state
    state --> sessionOut

    analyzeBody --> analyze
    imageFiles --> load
    analyze --> load
    load --> detect
    state -. "session" .-> detect
    detect --> isAnimal
    isAnimal -- "yes" --> cropStep
    cropStep --> classify
    state -. "session" .-> classify
    isAnimal -- "no, e.g. human" --> result
    classify --> result
    load -. "cannot be read" .-> skipped["logged, left out of results"]
    result --> analyzeOut
```

The session is built on the first request that needs it (`get_session` in `api/routes.py`) or by `POST /api/v1/session`, which builds the new session completely before it replaces the running one.

| Situation | Response |
| --- | --- |
| Session cannot be built on a `GET /session` or `/analyze` request (config unset, invalid, or weights not downloadable) | 503 with the reason; the next request tries again |
| `POST /session` with an invalid config | 422; the old session keeps running |
| `POST /session` with a failed download (`hf_repo`, or inside the SpeciesNet SDK) | 502; the old session keeps running |
| Malformed request body or empty `image_paths` | 422 |
| An image cannot be read (missing, not an image, outside the watch folder) | 200; the image is logged and left out of `results` |
| A model fails on a loaded image | 500 (a server fault, not handled per image) |

### Adding a model type

1. Subclass `Detector` or `Classifier` in a new backend module under `backends/` and implement `_raw_boxes` or `_probabilities`; the base class applies the image check, confidence filtering, sorting and labelling. Give the class a keyword-only constructor that takes ready objects and checks them against each other, a config class (a subclass of `DetectorConfig` or `ClassifierConfig` with `type: Literal["<class name>"]`) as its `Config` attribute, which validates every key so that configuration errors surface before any download, and a `from_config` classmethod that only loads what the parsed config names. A backend imports only `core` and its own modules.
2. Add a row to the table of `ModelRegistry` (`registry.py`), which is the single place that maps the config key `type` to a class. Add a new backend module to the "backends are independent of each other" contract in `pyproject.toml`.
3. Add tests first, following the workflow in [AGENTS.md](AGENTS.md#workflow), and describe the new config keys in this README.
