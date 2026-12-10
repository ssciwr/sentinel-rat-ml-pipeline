# Architecture

## Modules

The code lives in `src/ml_pipeline/`. Dependencies point downwards. The API calls the `analysis` and `session` features and gives `session` access to the model registry through a lookup function. The registry names the backends. Features and backends depend on their own package and `core`.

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

Outside the package, `configs/` holds the baseline model configs, `tests/` the unit, property-based and integration tests, and the [Dockerfile](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/Dockerfile) builds the container.

## Architecture checks

[Import Linter](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/pyproject.toml) checks three contracts.

- The entry layer (`main`, `api`, `config`, and `registry`) can call the features or `core`. The middle-layer packages (`analysis`, `session`, and `backends`) can call `core` and must remain independent of one another. The layer list covers every top-level package and module under `ml_pipeline`.
- The YOLO, SpeciesNet, and ONNX backends are independent. Shared code belongs in `core`.
- The entry layer must not import a backend. The registry stores the module and class names as strings so imports happen when the session selects a model.

Run `pre-commit run import-linter --all-files` from the repository root. The [pre-commit hook](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/.pre-commit-config.yaml) checks the source tree against the contracts in `pyproject.toml`.

## Module dependencies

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

## Class diagrams

### Model hierarchy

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

### Model configs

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

### ONNX bundle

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

### Session and schemas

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

## Flow of configuration and data

Configuration selects the models, and images flow through them per request. The active **session** holds the running models and their source configs.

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
