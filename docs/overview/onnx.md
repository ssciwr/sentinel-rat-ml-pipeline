# ONNX

ONNX (Open Neural Network Exchange) is a format for representing machine learning models as computation graphs. The service runs exported detector and classifier graphs on the CPU using ONNX Runtime. [Introduction to ONNX](https://onnx.ai/onnx/intro/) · [ONNX Runtime documentation](https://onnxruntime.ai/docs/)

Choose `OnnxDetector` or `OnnxClassifier` in the deployment config. Each model is shipped as a versioned **bundle**, either in a local directory or in a Hugging Face Hub repository pinned to a commit. Its manifest describes the graph, model identity, class list and preprocessing. The bundle format is shared with the [experiments repository](https://github.com/ssciwr/smartrodent_experiments).

## Deployment configuration

| Key | Required | Meaning |
| --- | --- | --- |
| `type` | yes | `OnnxDetector` or `OnnxClassifier`. |
| `bundle_path` | one of `bundle_path` / `hf_repo` | Local bundle directory. A file that resolves outside it (e.g. through a symlink) is rejected. |
| `hf_repo` | one of `bundle_path` / `hf_repo` | Hugging Face Hub repository with the bundle files. |
| `hf_revision` | with `hf_repo` | Full 40-character commit hash. Branches and tags are rejected, so a deployment is reproducible. All bundle files are fetched at that commit. |
| `conf_limit` | yes | Minimum confidence, in [0, 1]. |
| `label_map` | detectors, optional | See [Deployment configs](model-configs.md#shared-config-keys). |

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

## Bundle layout

Each bundle requires three files.

- `config.yaml` — The versioned manifest containing the model identity, ONNX graph path, opsets, tensors, class order, and preprocessing.
- The `.onnx` file named by `model_file` — A path relative to the bundle root. Use a self-contained graph with standard ONNX operators and tensor data embedded in the graph. External tensor data files, custom operators and model-local functions are rejected.
- `README.md` — The bundle's model card. Record the model version, provenance, evaluation results, intended use, and out-of-scope use here, including any calibration the graph contains. The service does not parse it; it returns the text as `card` in the session endpoints.

## Manifest schema

The service validates version 1 manifests and rejects unknown keys.

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer, must be `1` | Version of this contract. `1` is currently the only version; any future change of the format becomes version 2, and so on. |
| `role` | `classifier` or `detector` | Must match the deployment's `type`. |
| `info` | mapping | `name` and `version` (both non-empty strings; quote numeric versions such as `"0.2"`) and an optional `description`. Reported in analysis results and the model card. |
| `model_file` | string | Path of the graph relative to the bundle root: a POSIX path to a `.onnx` file, not absolute, without `..`. |
| `opsets` | mapping `{ai.onnx: <int>}` | Must equal the opset imports of the graph exactly. |
| `input` | mapping `name`, `dtype`, `shape` | The graph's single input. `dtype` is `float32`; `shape` is `[1 or null, 3, H, W]`. Use `null` for a dynamic dimension. |
| `output` | mapping `name`, `dtype`, `shape`, `score_semantics`, detector only: `box_coordinates` | The graph's single output. `dtype` is `float32`, `score_semantics` is `probabilities`. `box_coordinates` is `relative` or `input_pixels` (see [Detector](#detector)); it is required for detectors, without a default, and not allowed for classifiers. The shape depends on the role (below). |
| `classes` | non-empty list | Classifier: taxonomy entries in output order. Detector: label strings, indexed by the class column of the output. |
| `preprocessing` | non-empty list | Ordered torchvision v2 transforms. Each entry has a `name` (matched ignoring case and underscores, so `to_dtype` is `ToDtype`) and optional positional `args` and named `kwargs`. |

Session building checks the graph against the manifest: the opsets, the single input and output tensor (name, dtype and shape) and that the preprocessing can be built. The service also checks the dtype and shape of the tensors during inference for each image.

## Classifier

`classes` is a list of taxonomy entries with the optional string keys `kingdom`, `phylum`, `class_name`, `order`, `family`, `genus`, `species` and `common_name` (no other keys). The output shape is `[1 or null, C]` with `C` equal to the number of entries. The graph returns a float32 vector of class probabilities, one per entry, in that order. The probabilities sum to 1 and are used directly: the service does not apply a softmax.

*Taxonomy gaps.* In every classifier taxonomy (this list, `YoloClassifier`'s `classes` and SpeciesNet's label file), the known ranks of an entry, from `kingdom` down to `species`, must be contiguous. An unknown rank between two known ones (e.g. `class_name` and `genus` without `order` and `family`) is a config error and the classifier is not built. Ranks above the highest or below the deepest known rank may be left out, and an entry may have no rank at all; `common_name` is not a rank. Empty or whitespace-only names are rejected; an unknown name is `null` or missing.

*Rollup nodes.* When the [`classifications`](api.md#post-apiv1analyze) are rolled up, a node is identified by its whole rank path down to its level, so `{genus: Rattus}` and `{family: Muridae, genus: Rattus}` do not merge at genus level. Classes without any rank are never summed, and a family-level class joins its relatives only from family level upward.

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

## Detector

`classes` is a list of distinct, non-empty label strings. The output shape is `[1 or null, K, 6]`. The graph returns decoded rows `(x1, y1, x2, y2, score, class_index)` in float32:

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

## Preprocessing

The list holds public torchvision v2 transform names with arguments that YAML can express. Names ignore case and underscores; private names and the `Transform` base class are rejected. Torch dtypes (`dtype: float32`) and interpolation modes (`interpolation: bilinear`) are written as strings, whether passed in `args` or `kwargs`. The YOLO `preprocessing` key resolves names and strings the same way. The example converts an RGB image to a scaled float32 tensor and resizes it. Match the deterministic preprocessing used during training, including the operation order and interpolation. The service runs the graph on one image at a time; the tensor gets a leading dimension of size 1 because ONNX models expect one.

## Calibration

If a model is calibrated (e.g. temperature scaling), the calibration must be part of the exported graph: classifier probabilities are used exactly as the graph outputs them. The manifest has no calibration key; describe the method in the bundle's model card (`README.md`).

## Using a bundle

1. Export the model to ONNX with the opset and tensor names you declare. Embed all weights in the single `.onnx` file.
2. Write `config.yaml` and the model card `README.md` next to it.
3. Put the directory on the server and point `bundle_path` at it, or push it to a Hugging Face Hub repository and use `hf_repo` with the full commit hash as `hf_revision`.
4. Start the service, or call [`POST /api/v1/session`](api.md#post-apiv1session). A bad manifest or a graph that does not match it is reported as a config error (503 on the first request, 422 on `POST /session`).
