# Sentinel Rat ML Pipeline

Work in progress...

## Overview

FastAPI microservice for animal detection and species classification.

## API endpoints

- `POST /api/v1/analyze` — Analyze a batch of images
- `GET /health` — Health check

### Request

A non-empty list of image paths, relative to the watch folder. The service reads each image from `WATCH_FOLDER_DOCKER` (default `/data/images`), where the watch folder of sentinel-rat-pipeline is mounted read-only (see `docker-compose.yml` of sentinel-rat):

```json
{
  "image_paths": ["hd-zoo-01/image_20260728T170840Z.jpg", "hd-zoo-01/image_20260728T170905Z.jpg"]
}
```

### Response

One result per requested image, in request order. An image that can't be read (missing, or outside the watch folder) is logged and left out of the results, so the rest of the batch is still analyzed. Each result holds one entry in `detections` per detected object, each with zero or more species `classifications`. Only detections of class `animal` are classified; others (e.g. `person`) have an empty list. Bounding boxes are relative to the image size (0-1).

```json
{
  "results": [
    {
      "image_path": "hd-zoo-01/image_20260728T170840Z.jpg",
      "detection_model": {"name": "megadetector", "version": "v5a", "description": "..."},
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

## Test

```bash
pytest
```

## Example run

With an image at `$WATCH_FOLDER_DOCKER/hd-zoo-01/a.jpg`:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"image_paths": ["hd-zoo-01/a.jpg"]}'
```

The service reads each image but currently returns simulated results in the format above. Each image has one `animal` detection classified as black rat (0.87) or brown rat (0.10), with full taxonomy, and one unclassified `person` detection. Detection (`services/detection.py`) and classification (`services/classification.py`) are separate steps, combined per image in `services/analysis.py`.

## For developers

### Class diagrams

#### Model hierarchy

`Detector` and `Classifier` are the abstractions. Their `predict` checks the image, calls one abstract hook (`_raw_boxes` / `_probabilities`) and applies the shared postprocessing (confidence filter, stable sort, label map or taxonomy). They know nothing about weights, loading or preprocessing: a backend's keyword-only constructor takes ready objects (an SDK component) and does the checks between them, and its `from_config` classmethod takes the parsed config, loads the artifacts and calls the constructor. A model type is chosen by the `type` key of its config: `ModelRegistry.lookup` names its module, class and role, `load` imports the class, its `Config` validates the mapping (see [Model configs](#model-configs)) and `from_config` builds the model. Code shared by the two roles of a backend is in private module functions of the backend; code shared between backends is in `core`.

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
    class Taxonomy {
        +list root
    }

    Detector --> ModelMeta
    Classifier --> ModelMeta
    Classifier ..> Taxonomy : built from
```

#### Model configs

Every backend class has one config class, in its backend's module, on top of the bases in `core/config.py` and `core/weights.py`.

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
    }

    ModelConfig <|-- DetectorConfig
    ModelConfig <|-- ClassifierConfig
    ModelConfig <|-- WeightsFileConfig
    WeightsFileConfig *-- InfoConfig
```

### Adding a model type

1. Subclass `Detector` or `Classifier` in a new backend module under `backends/` and implement `_raw_boxes` or `_probabilities`; the base class applies the image check, confidence filtering, sorting and labelling. Give the class a keyword-only constructor that takes ready objects and checks them against each other, a config class (a subclass of `DetectorConfig` or `ClassifierConfig` with `type: Literal["<class name>"]`) as its `Config` attribute, which validates every key so that configuration errors surface before any download, and a `from_config` classmethod that only loads what the parsed config names. A backend imports only `core` and its own modules.
2. Add a row to the table of `ModelRegistry` (`registry.py`), which is the single place that maps the config key `type` to a class.
3. Add tests first, following the workflow in [AGENTS.md](AGENTS.md#workflow), and describe the new config keys in this README.
