# SpeciesNet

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
| `type`, `info`, `conf_limit`, `preprocessing` | As in [Deployment configs](model-configs.md#shared-config-keys). `preprocessing` must be present and empty. |
| `model_path` | Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an `hf:` id; the SDK downloads and caches remote models. Defaults to `kaggle:google/speciesnet/pyTorch/v4.0.3b/1` for the detector and `kaggle:google/speciesnet/pyTorch/v4.0.3a/1` for the classifier. |
| `label_map` | Detector only, optional. |
| `hf_repo`, `hf_filename`, `hf_revision` | Not supported: they fetch a single file, but a SpeciesNet model is a folder. Use an `hf:` id as `model_path`. |

- **Detector.** Uses SpeciesNet's detector (MegaDetector v5a). It returns the labels `animal`, `human` and `vehicle`, all boxes above `conf_limit`.
- **Classifier.** Runs SpeciesNet's crop classifier on each crop; only crop classifiers (`always_crop` models) are accepted. It has no `classes` key: the taxonomy comes from the model's label file. Its probabilities are the raw classifier output, without SpeciesNet's geofencing and SpeciesNet-style taxonomic rollup; only the service's simple rollup applies to the `classifications` (see [`POST /api/v1/analyze`](api.md#post-apiv1analyze)). A few model outputs share a taxonomy (their label lines differ only in SpeciesNet's internal id); their probabilities are summed into one classification.
- **Downloads.** Both models also fetch the MegaDetector v5a weights from GitHub on first use, as listed in their `info.json`.

## Baseline configs

[`configs/speciesnet_detector.yaml`](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/configs/speciesnet_detector.yaml) (SpeciesNet v4.0.3b detector) and [`configs/speciesnet_classifier.yaml`](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/configs/speciesnet_classifier.yaml) (SpeciesNet v4.0.3a crop classifier) form a validation baseline. The SDK downloads both models from Kaggle (and the MegaDetector weights from GitHub) on first use.
