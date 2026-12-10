# HTTP API

FastAPI serves the interactive HTTP reference at `/docs` and the OpenAPI schema at `/openapi.json` on the running service.

| Endpoint | Purpose |
| --- | --- |
| [`POST /api/v1/analyze`](#post-apiv1analyze) | Detect animals in the listed images and classify their species |
| [`GET /api/v1/session`](#get-apiv1session) | Describe the running models (returns model cards) |
| [`POST /api/v1/session`](#post-apiv1session) | Build a new session and replace the running one |
| [`GET /health`](#get-health) | Liveness check |
| [`GET /`](#service-info) | Service name and links |

## Conventions

- Requests and responses are JSON (`Content-Type: application/json`).
- Image paths are paths **on the server's file system** (inside the container when running in Docker).
- `GET /api/v1/session` and `/analyze` need a running session; it is built on first use (see [Sessions](sessions.md)).
- Status codes:

| Status | Meaning |
| --- | --- |
| 200 | Success. For `/analyze` this includes images that could not be read: they are logged and left out of `results`. |
| 422 | The request is invalid: malformed body, empty `image_paths`, or (`POST /session`) an invalid model config, including a detector whose labels (after `label_map`) lack `animal`. |
| 502 | `POST /session` only: a model download failed, from the Hugging Face Hub (`hf_repo`: ONNX bundle or YOLO weights) or inside the SpeciesNet SDK (Kaggle, GitHub, `hf:` model ids). |
| 503 | There is no session and it cannot be built (setting unset, invalid config, download failure). The body's `detail` gives the reason. The next request tries again. |
| 500 | A model failed on a loaded image. This is a server fault and is not reported per image. |

## POST /api/v1/analyze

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
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `detection_model`, `classification_model` | The `info` of the models that produced the result. It comes from the ONNX bundle manifest or the model's deployment config. |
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

## GET /api/v1/session

**Purpose.** Show which models are running, where they came from and how they are configured.

**Usage.** Call it without a body. If there is no session yet it is built first, so the call can take a while on a fresh server and can answer 503 (see [Sessions](sessions.md)).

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

## POST /api/v1/session

**Purpose.** Build a new session and replace the running one, to reload the models or switch to other models without restarting the server.

**Usage.** The body is optional. It may hold deployment configs (the YAML keys of [Model deployments](model-configs.md), written as JSON objects) for `detector` and/or `classifier`. A role without an uploaded config is built from the config file named by its environment variable, which is re-read from disk. Without a body, both roles are re-read from their files, so this call also picks up edited config files.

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

## GET /health

**Purpose.** Liveness check for load balancers and container health checks.

**Usage.** Returns immediately and does not build or touch the session, so it answers `ok` even when the models are not configured.

**Response.**

```json
{"status": "ok"}
```

## Service info

`GET /`

**Purpose.** Tell a human or a script what the service is.

**Response.**

```json
{"service": "ml-pipeline", "docs": "/docs", "health": "/health"}
```
