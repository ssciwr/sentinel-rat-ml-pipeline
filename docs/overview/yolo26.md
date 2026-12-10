# Ultralytics YOLO and YOLO26

`YoloDetector` and `YoloClassifier` run Ultralytics detection and classification weights. YOLO26 is one example, with assets such as `yolo26n.pt` for detection and `yolo26n-cls.pt` for classification. [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)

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
| `type`, `info`, `conf_limit`, `preprocessing`, `label_map` | As in [Deployment configs](model-configs.md#shared-config-keys). |
| `model_path` | Weights file. A relative path resolves against the server's working directory. May also be an Ultralytics asset name such as `yolo26n.pt`, which Ultralytics downloads. |
| `hf_repo`, `hf_filename`, `hf_revision` | Instead of `model_path`: a file on the Hugging Face Hub (`hf_revision` optional). Give exactly one weights source. |
| `classes` | `YoloClassifier` only: one taxonomy entry per model output, in order, with the keys and the gap rule listed for the [ONNX classifier](onnx.md#classifier). The count must equal the model's number of classes. |

The weights must match the role: detector weights for `YoloDetector`, classifier weights for `YoloClassifier`. A detector's labels are the class names stored in the weights. The preprocessing must keep a PIL image, because Ultralytics letterboxes and normalises images itself.
