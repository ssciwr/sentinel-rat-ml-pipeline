# Model handling and the analysis service

This document records the implemented model-handling design and the ONNX bundle contract agreed for sharing models with the experiments repository. The API and deployment examples in `README.md` describe the current service.

## 1. Requirements

- Every model's `predict` accepts one RGB `PIL.Image` and returns `(probabilities, payload)`. Detectors return labelled detections and their scores; classifiers return a full probability vector and taxonomy-bearing classifications. Models do not load image files.
- The analysis service loads each image once, detects objects, and classifies the crop of each detection labelled `animal`. Other detections have no classifications. Request paths must be absolute; unreadable images get an error and empty detections without preventing other images from being analysed.
- Inference runs on CPU, one image or crop at a time. Detectors return relative bounding boxes. Their optional `label_map` renames model labels before the service selects animal detections.
- The supported model types are `OnnxDetector`, `OnnxClassifier`, `YoloDetector`, `YoloClassifier`, `SpeciesnetDetector`, and `SpeciesnetClassifier`.
- ONNX models use a versioned bundle from a local directory or a pinned Hugging Face Hub repository. The bundle declares identity, graph, opsets, tensor contracts, classes, preprocessing, and calibration. Its model card documents provenance and intended use.
- ONNX classifiers return probabilities. The service validates and uses them directly, then applies the configured confidence threshold, sorting, and taxonomy mapping. It does not apply softmax a second time. Version 1 supports `calibration: {method: none}`.
- SpeciesNet uses its SDK preprocessing and remains the baseline detector. YOLO and SpeciesNet retain their existing configuration and loading behavior.

## 2. Model and session design

`ModelBase.predict` checks the image and delegates preprocessing and inference to the selected adapter. `DetectorBase` applies the confidence threshold, sorts scores descending, maps labels, and constructs detections. `ClassifierBase` filters and sorts classifications while preserving the full probability vector. Equal scores keep their original order.

```mermaid
classDiagram
    class ModelBase~T~ {
        +predict(image) tuple[Tensor, list[T]]
    }
    class DetectorBase
    class ClassifierBase
    class OnnxDetector
    class OnnxClassifier
    class YoloDetector
    class YoloClassifier
    class SpeciesnetDetector
    class SpeciesnetClassifier
    ModelBase <|-- DetectorBase
    ModelBase <|-- ClassifierBase
    DetectorBase <|-- OnnxDetector
    DetectorBase <|-- YoloDetector
    DetectorBase <|-- SpeciesnetDetector
    ClassifierBase <|-- OnnxClassifier
    ClassifierBase <|-- YoloClassifier
    ClassifierBase <|-- SpeciesnetClassifier
```

The running detector and classifier form a `Session`. On first use, the service builds it from `DETECTOR_CONFIG` and `CLASSIFIER_CONFIG`; empty environment values count as unset. `POST /api/v1/session` can supply a deployment config for either role and rebuilds omitted roles from their environment settings. A replacement is built fully before it is installed, so load-time failures leave the running session intact. `GET /api/v1/session` describes the running models. Initial build failures return 503; replacement config failures return 422 and Hub artifact download failures return 502.

For each image, the service loads it as RGB with EXIF orientation applied, runs the detector, crops each `animal` box, and runs the classifier on the crop. Only image loading errors become per-image errors; inference failures propagate as service errors. Truncated images are accepted as far as Pillow can decode them.

## 3. ONNX bundle

An ONNX deployment selects `OnnxClassifier` or `OnnxDetector`, a `conf_limit` in `[0, 1]`, and exactly one source. A detector may also set `label_map`.

```yaml
type: OnnxDetector
bundle_path: /etc/ml/animal-detector
conf_limit: 0.25
label_map: {rodent: animal}
```

For a Hub bundle, replace `bundle_path` with `hf_repo` and `hf_revision`. The revision must be a full 40-character commit hash. All three files are resolved from that same immutable revision:

1. `config.yaml`, the versioned serving manifest.
2. The `.onnx` graph named by `model_file`, relative to the bundle root. It is self-contained, with embedded tensor data and standard ONNX operators. External tensor data, custom operators, and model-local functions are rejected.
3. `README.md`, the model card. It should describe the model version, provenance, evaluation, intended use, and out-of-scope use. The service requires the file to exist but does not parse or validate its narrative.

### 3.1 Manifest and preprocessing

The following is a classifier example. Tensor names, shapes, opset, taxonomy, and preprocessing must match the exported model and training pipeline.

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

`info.name` and `info.version` are required non-empty strings; `description` is optional. Classifier `classes` is an ordered non-empty list of `Taxon` mappings; detector `classes` is an ordered non-empty list of distinct, non-empty label strings. The manifest rejects unknown fields. Use YAML `null` for a dynamic axis. Input is float32 NCHW `[1 or null, 3, H, W]` and the runtime adds a batch dimension for one image.

Preprocessing is an ordered list of public `torchvision.transforms.v2` class names with optional positional `args` and keyword `kwargs`. The service constructs the recipe dynamically, validates constructor arguments, and decodes dtype and interpolation strings. The recipe is responsible for the complete image-to-tensor conversion. Match training preprocessing, including resize order, interpolation, scaling, and normalization. The example matches the experiments classifier export's RGB float32 scaling and square resize when its size and resize settings match.

### 3.2 Output and validation

- Classifier output is float32 `[1, C]`, where `C` matches the number of taxonomy entries. Each value is in `[0, 1]` and the values sum to 1. The service uses them directly and returns the full vector plus the thresholded classifications.
- Detector output is float32 `[1, K, 6]`, with rows `(x1, y1, x2, y2, score, class_index)`. Coordinates must be normalized to the original image, so preprocessing and the graph must preserve or account for its geometry. Scores are in `[0, 1]`; zero-score rows are padding and are dropped. Kept boxes and integer class indices are validated before label mapping and sorting.
- Session construction validates the manifest, graph, opset imports, and graph input/output signatures, and constructs the transform pipeline. The CPU ONNX Runtime receives the same graph bytes that were validated. Preprocessing output dtype and shape are checked per image during inference, so an incompatible transform result can fail after session construction.
- The experiments repository also exports SupCon embeddings. Those are not class probabilities and do not satisfy the classifier output contract without a classifier head.

## 4. YOLO and SpeciesNet

YOLO uses Ultralytics for detection or classification. Its detector labels come from the model; its classifier config supplies one `Taxon` per class. YOLO manages its own backend input processing and its configured preprocessing must leave a PIL image. Known Ultralytics asset names may trigger a download.

SpeciesNet uses its SDK preprocessing and exposes detector labels `animal`, `human`, and `vehicle`. The SDK drops detections below 0.01, so its configured `conf_limit` must be at least 0.01. Its classifier gets its taxonomy from the model label file. `configs/speciesnet_detector.yaml` selects the v4.0.3b detector and `configs/speciesnet_classifier.yaml` selects the v4.0.3a crop classifier as the baseline. The SDK can load local model folders, Kaggle IDs, and `hf:` IDs; first use may download model artifacts. These backends keep their existing model configuration and loading paths.

## 5. Verification

- Exercise the public model and session interfaces with tiny real ONNX graphs and local bundles, including classifier probabilities, threshold ordering, detector boxes, labels, and padding.
- Verify ordered torchvision recipes and parity with the producer's preprocessing; check invalid transforms, graph signatures, opsets, class counts, and bundle files.
- Exercise Hub loading against a pinned offline snapshot, including incomplete or unavailable artifacts, and confirm a failed session reload preserves the running session.
- Keep Hypothesis coverage for model payload and image-cropping properties, YOLO tests with cached pretrained weights, and SpeciesNet SDK stubs. Real SpeciesNet inference remains opt-in via `RUN_SPECIESNET_INTEGRATION=1`.
- Run `pytest --cov=ml_pipeline --cov-report=term-missing` and `pytest --cov=ml_pipeline --cov-report=term-missing --cov-branch` from the project environment.

## 6. Boundaries and later work

Batching, GPU inference, crop margins, and additional detector output formats are outside this contract. Version 1 specifies no fitted calibration method. A future calibration method needs an explicit method and parameters shared with the model producer. Deployments using raw detector outputs must convert them to the decoded row contract or agree on a separate adapter contract.
