# Sentinel Rat ML Pipeline

Work in progress...

## Overview

FastAPI microservice for animal detection and species classification.

## API endpoints

- `POST /api/v1/analyze` — Analyze a batch of images
- `GET /api/v1/session` — Model cards of the running models
- `POST /api/v1/session` — Start a new session (load or reload the models)
- `GET /health` — Health check

### Request

A non-empty list of absolute image paths (a relative path is rejected with 422):

```json
{
  "image_paths": ["/data/CAM01/CAM01_image_20260728T170840Z.jpg", "/data/CAM01/CAM01_image_20260728T170905Z.jpg"]
}
```

### Response

One result per requested image, in request order. Each result holds one entry in `detections` per detected object, each with zero or more species `classifications`. `detected_class` is the detector's label (SpeciesNet: `animal`, `human` or `vehicle`), optionally renamed by the detector config's `label_map`. Only detections of class `animal` are classified; others (e.g. `human`) have an empty list. Bounding boxes are relative to the image size (0-1). Taxonomy fields the classifier does not know are `null`; this includes `genus` for family- or order-level classes such as SpeciesNet's `rodent`.

`error` is `null`, or a message if the image could not be loaded (missing file, not an image); such a result has empty `detections`, and the other images are analysed normally. Truncated images are analysed as far as they decode.

```json
{
  "results": [
    {
      "image_path": "/data/CAM01/CAM01_image_20260728T170840Z.jpg",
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
      ],
      "error": null
    },
    ...
  ]
}
```

## Session and models

The running detector and classifier form the **session**. It is built on the first request that needs it, from the YAML config files named by the environment variables `DETECTOR_CONFIG` and `CLASSIFIER_CONFIG` (an empty value counts as unset), and reused afterwards. The service reads the process environment only, so load an env file yourself, e.g. `docker run --env-file .env ...` or `set -a; . ./.env; set +a` (`.env.example` points at the baseline configs below). If the session cannot be built (setting unset, invalid config, download failure), `GET /api/v1/session` and `/analyze` answer **503** with the reason, and the next request tries again.

`GET /api/v1/session` returns when the session was built and one model card per model:

```json
{
  "created_at": "2026-11-18T12:00:00Z",
  "models": [
    {"role": "detector", "type": "SpeciesnetDetector", "info": {"name": "speciesnet-detector", "version": "v4.0.3b", "description": "..."},
     "source": "configs/speciesnet_detector.yaml", "conf_limit": 0.1, "weights": "kaggle:google/speciesnet/pyTorch/v4.0.3b/1",
     "labels": ["animal", "human", "vehicle"]},
    {"role": "classifier", "type": "SpeciesnetClassifier", "info": {"name": "speciesnet-classifier", "version": "v4.0.3a", "description": "..."},
     "source": "configs/speciesnet_classifier.yaml", "conf_limit": 0.05, "weights": "kaggle:google/speciesnet/pyTorch/v4.0.3a/1",
     "num_classes": 2498}
  ]
}
```

`source` identifies the deployment config file or is `request` for an uploaded config. `weights` shows the selected model path, the ONNX graph path within a local bundle, or `hf:<repo>/<file>[@<revision>]` for a Hub file. Detector cards list the labels the detector returns (after `label_map`). Classifier cards list the number of classes.

`POST /api/v1/session` builds a new session and replaces the running one. Its optional body holds deployment configs (the YAML keys below, as JSON objects) for `detector` and/or `classifier`. For each role without an uploaded config, the server re-reads the config file named by its environment variable. This example selects an ONNX classifier at a pinned Hugging Face Hub commit and uses the configured detector.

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

The new session is fully built before it replaces the old one. Invalid configs give **422** and failed `hf_repo` artifact downloads give **502**. In both cases, the old session keeps running. Download failures inside the SpeciesNet SDK (Kaggle, GitHub, `hf:` model ids) count as config errors (**422**). The `detail` of a 422 is a message for config errors and FastAPI's list of validation errors for a malformed body (e.g. an unknown role). The response is the new session's model cards.

**Security** — Model configs choose the artifacts the server loads. Some backends deserialize pickled checkpoints, which can run code when loaded. Use trusted model sources and restrict the session endpoint to trusted clients.

For every requested image, `services/analysis.py` loads the image once, runs the detector on it (`services/detection.py`), crops each `animal` detection and classifies the crop (`services/classification.py`). Images are processed one at a time, on CPU.

### ONNX deployments

Use `OnnxDetector` or `OnnxClassifier` with either `bundle_path` or the Hub pair `hf_repo` and `hf_revision`. Hub deployments require a full 40-character commit hash and fetch all bundle files at that commit. Set `conf_limit` between 0 and 1. Detectors also accept an optional `label_map`.

For example, a local detector deployment file could contain the following.

```yaml
type: OnnxDetector
bundle_path: /etc/ml/animal-detector
conf_limit: 0.25
label_map: {rodent: animal}
```

Each bundle has three files.

- `config.yaml` — The versioned manifest containing the model identity, ONNX graph path, opsets, tensors, class order, preprocessing, and calibration.
- The `.onnx` file named by `model_file` — A path relative to the bundle root. Use a self-contained graph with standard ONNX operators and tensor data embedded in the graph.
- `README.md` — The bundle's model card. Record the model version, provenance, evaluation results, intended use, and out-of-scope use here.

This classifier manifest is for an export with two classes and 448 × 448 input.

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
calibration: {method: none}
```

Use the tensor names, dimensions, and opset from the actual export. Use `null` for a dynamic dimension in the manifest. Preprocessing is an ordered list of public torchvision v2 transform names with optional positional `args` and named `kwargs`. The example converts an RGB image to a scaled float32 tensor and resizes it. Match the deterministic preprocessing used during training, including the operation order and interpolation. The service adds the batch dimension and runs the graph through CPU ONNX Runtime. Version 1 supports `calibration: {method: none}`.

Session loading validates the graph signature and constructs the transform pipeline. The service checks the resulting tensor's dtype and shape for each image during inference. Session rollback applies to errors raised while loading the session.

- A classifier returns a float32 `[1, C]` vector of class probabilities, one per taxonomy entry in `classes`, in that order. The probabilities sum to 1 and are used directly.
- A detector uses `role: detector` and a list of label strings as `classes`. Its float32 output is decoded `[1, K, 6]` rows of `(x1, y1, x2, y2, score, class_index)`. Corners are normalized to the original image, so the preprocessing and graph must preserve or account for its geometry. Scores lie between 0 and 1. Rows with score 0 are padding. The service filters detections by confidence, ranks them, and applies the deployment's optional label map.

### YOLO and SpeciesNet deployments

These backends use their existing config format, as shown in this YOLO classifier example.

```yaml
type: YoloClassifier               # YoloDetector | SpeciesnetDetector | YoloClassifier | SpeciesnetClassifier
info:                              # reported as detection_model / classification_model
  name: rodent-classifier
  version: "0.1"
  description: Rodent species classifier
model_path: /etc/ml/rodent-cls.pt  # relative paths resolve against the server's working directory;
                                   # or hf_repo + hf_filename (+ hf_revision) for the Hugging Face Hub
conf_limit: 0.25                   # [0, 1]; SpeciesNet: [0.01, 1]
preprocessing: {}                  # required; torchvision v2 transforms, e.g. {resize: {size: [448, 448]}}; SpeciesNet: empty
classes:                           # classifiers: one taxonomy entry per model output, in order
  - {genus: Rattus, species: norvegicus, common_name: brown rat}
# label_map: {cat: animal}         # detectors, optional: rename model labels
```

- `SpeciesnetDetector` uses SpeciesNet's detector (MegaDetector v5a); `model_path` defaults to `kaggle:google/speciesnet/pyTorch/v4.0.3b/1`, which the SDK downloads from Kaggle on first use.
- `SpeciesnetClassifier` uses SpeciesNet's crop classifier on each crop; `model_path` defaults to `kaggle:google/speciesnet/pyTorch/v4.0.3a/1` (only crop classifiers are accepted). It has no `classes` key: the taxonomy comes from the model's label file. Its output is the raw classifier, without SpeciesNet's geofencing and taxonomic rollup; a few classes share a taxonomy (they differ only in SpeciesNet's internal id), so one crop can get two classifications with the same taxonomy.
- SpeciesNet `model_path`s may be a local model folder, a `kaggle:` id or an `hf:` id (all handled by the SDK; `hf_repo`/`hf_filename` are not supported because a SpeciesNet model is a folder). Both SpeciesNet models also fetch the MegaDetector v5a weights from GitHub on first use, as listed in their `info.json`.
- YOLO models are ultralytics weights; `model_path` may be an ultralytics asset name such as `yolo26n.pt`, which ultralytics downloads.

### Baseline configs

`configs/speciesnet_detector.yaml` (SpeciesNet v4.0.3b detector) and `configs/speciesnet_classifier.yaml` (SpeciesNet v4.0.3a crop classifier) form a validation baseline. The SDK downloads both models from Kaggle (and the MegaDetector weights from GitHub) on first use.

## Test

```bash
pytest
```

The YOLO tests download two small pretrained models into the pytest cache on first use. The real SpeciesNet tests are opt-in: `RUN_SPECIESNET_INTEGRATION=1 pytest`.

## Example run

```bash
DETECTOR_CONFIG=configs/speciesnet_detector.yaml CLASSIFIER_CONFIG=configs/speciesnet_classifier.yaml python -m ml_pipeline.main

curl http://127.0.0.1:8000/api/v1/session

curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_paths": ["/data/a.jpg", "/data/b.jpg"]}'
```
