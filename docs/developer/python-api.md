# Python API reference

Selected Python entry points, model extension hooks, and shared types. The documentation site renders these entries from the source docstrings. See the [HTTP API reference](../overview/api.md) for routes and JSON payloads.

## Application setup

### `ml_pipeline.main`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/main.py)

::: ml_pipeline.main.create_app

::: ml_pipeline.main.main

### `ml_pipeline.config`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/config.py)

::: ml_pipeline.config.Settings
    options:
      members: [ML_PIPELINE_PORT, DETECTOR_CONFIG, CLASSIFIER_CONFIG, WATCH_FOLDER_DOCKER]

## Image analysis

### `ml_pipeline.analysis.pipeline`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/analysis/pipeline.py)

::: ml_pipeline.analysis.pipeline.analyze_images

### `ml_pipeline.analysis.schemas`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/analysis/schemas.py)

::: ml_pipeline.analysis.schemas.AnalyzeResponse
    options:
      members: [results]

::: ml_pipeline.analysis.schemas.ImageResult
    options:
      members: [image_path, detection_model, classification_model, detections]

## Session management

### `ml_pipeline.session.session`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/session/session.py)

::: ml_pipeline.session.session.ConfigSource
    options:
      members: [from_file, from_request]

::: ml_pipeline.session.session.Session
    options:
      members: [build, info]

::: ml_pipeline.session.session.build_session

::: ml_pipeline.session.session.SessionConfigError

### `ml_pipeline.session.schemas`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/session/schemas.py)

::: ml_pipeline.session.schemas.SessionInfo
    options:
      members: [created_at, models]

::: ml_pipeline.session.schemas.DetectorCard
    options:
      members: [role, labels]

::: ml_pipeline.session.schemas.ClassifierCard
    options:
      members: [role, num_classes]

### `ml_pipeline.registry`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/registry.py)

::: ml_pipeline.registry.ModelRegistry
    options:
      members: [lookup]

### `ml_pipeline.core.model_type`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/core/model_type.py)

::: ml_pipeline.core.model_type.ModelType
    options:
      members: [load]

## Backend interfaces

### `ml_pipeline.core.detector`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/core/detector.py)

::: ml_pipeline.core.detector.Detector
    options:
      merge_init_into_class: true
      members: [output_labels, predict, _raw_boxes]

### `ml_pipeline.core.classifier`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/core/classifier.py)

::: ml_pipeline.core.classifier.Classifier
    options:
      merge_init_into_class: true
      members: [predict, _probabilities]

### `ml_pipeline.core.config`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/core/config.py)

::: ml_pipeline.core.config.ModelConfig
    options:
      members: [type, conf_limit]

::: ml_pipeline.core.config.DetectorConfig
    options:
      members: [label_map]

::: ml_pipeline.core.config.ClassifierConfig

## Shared model and result types

### `ml_pipeline.core.types`

[Source](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/core/types.py)

::: ml_pipeline.core.types.ModelInfo
    options:
      members: [name, version, description]

::: ml_pipeline.core.types.ModelMeta

::: ml_pipeline.core.types.Detection
    options:
      members: [detected_class, confidence, bbox, classifications]

::: ml_pipeline.core.types.BoundingBox
    options:
      members: [x_min, y_min, x_max, y_max]

::: ml_pipeline.core.types.Classification
    options:
      members: [confidence]

::: ml_pipeline.core.types.Taxon
    options:
      members: [kingdom, phylum, class_name, order, family, genus, species, common_name]

::: ml_pipeline.core.types.Taxonomy
    options:
      members: [RANKS]
