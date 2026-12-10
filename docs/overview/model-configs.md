# Model deployment configs

A deployment config says which model class to run and where its weights come from. For each role (detector, classifier) one config file is named by `DETECTOR_CONFIG` or `CLASSIFIER_CONFIG`, or one JSON object is uploaded with `POST /api/v1/session`. The two formats have the same keys.

## Shared config keys

The key `type` selects the model class. All other keys are settings of that class: unknown or missing keys and invalid values are errors. A config is validated as a whole when it is parsed, and both configs of a session are parsed before any model is loaded, so these errors surface before any download. Only checks that need the loaded model (such as `label_map` keys, the class count of YOLO weights or the SpeciesNet model type) come later.

| `type` | Role | Backend | Weights from |
| --- | --- | --- | --- |
| `OnnxDetector` | detector | [CPU ONNX Runtime](onnx.md), versioned bundle | local bundle directory or pinned Hugging Face Hub commit |
| `OnnxClassifier` | classifier | [CPU ONNX Runtime](onnx.md), versioned bundle | local bundle directory or pinned Hugging Face Hub commit |
| `SpeciesnetDetector` | detector | [SpeciesNet SDK](speciesnet.md) (MegaDetector) | local folder, `kaggle:` or `hf:` id |
| `SpeciesnetClassifier` | classifier | [SpeciesNet SDK](speciesnet.md) (crop classifier) | local folder, `kaggle:` or `hf:` id |
| `YoloDetector` | detector | [Ultralytics](yolo26.md) | local weights file, Ultralytics asset name or Hub file |
| `YoloClassifier` | classifier | [Ultralytics](yolo26.md) | local weights file, Ultralytics asset name or Hub file |

The table lists the shared keys and which model types accept them.

| Key | Applies to | Meaning |
| --- | --- | --- |
| `info` | SpeciesNet, YOLO (ONNX takes it from the bundle) | `name` (required), `version` and `description`, no other keys; reported as `detection_model` / `classification_model` in analysis results. |
| `conf_limit` | all | A number (not a string or boolean): the minimum confidence in [0, 1] of returned boxes or classifications (classifications with a relative float tolerance of 1e-6). `SpeciesnetDetector` requires [0.01, 1]. |
| `label_map` | detectors, optional | Renames model labels, e.g. `{rodent: animal}`; non-empty strings to non-empty strings. Its keys must be labels the model emits. Applied before the service picks `animal` detections for classification. |
| `preprocessing` | SpeciesNet, YOLO (ONNX takes it from the bundle) | Required, may be empty. A mapping of torchvision v2 transform names to keyword arguments, in application order, e.g. `{resize: {size: [448, 448]}}`. Names ignore case and underscores, and `dtype` and `interpolation` strings stand for the torch dtype and interpolation mode (as in [ONNX bundles](onnx.md#preprocessing)); unknown names are rejected when the config is parsed, bad arguments when the model is built. Must be empty for SpeciesNet, which preprocesses images itself. |
| `classes` | `YoloClassifier` | One taxonomy entry per model output, in output order. ONNX takes the classes from the bundle and SpeciesNet from the model's label file. |
