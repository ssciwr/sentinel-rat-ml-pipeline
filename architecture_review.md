# Architecture Review and Refactoring Plan

Stage: IMPLEMENTATION. Decisions D1-D6 are settled (section 6); phases run in order, each with its own approved test list.

Scope: `src/`, and `tests/` for structure only. Line numbers refer to the working tree at the time of the review (rollup feature included, uncommitted). Since then `main` was merged and the analyze endpoint switched to `main`'s watch-folder contract (relative paths, unreadable images left out), so line numbers in `services/` and `api/` have shifted; the findings still hold. The findings and the plan were checked independently by the reviewer subagent; its corrections are folded in.

## 1. Current shape

### Current import graph

Red: breaks the target rules. Orange: points the right way, but at a module in the wrong layer (core types living in the API schema module).

```mermaid
flowchart TD
  main --> config
  main --> routes[api/routes]
  routes --> sv_analysis[services/analysis]
  routes --> sv_session[services/session]
  routes --> sch_analysis[schemas/analysis]
  routes --> sch_session[schemas/session]
  routes -->|WeightsDownloadError| model[models/model]
  sv_analysis --> sv_detection[services/detection]
  sv_analysis --> sv_classification[services/classification]
  sv_analysis --> sv_images[services/images]
  sv_analysis -->|Session type| sv_session
  sv_analysis --> sch_analysis
  sv_detection --> model
  sv_classification --> model
  sv_images --> sch_analysis
  sv_session -->|global settings| config
  sv_session --> model
  sv_session --> sch_session
  sch_session -->|ModelInfo| sch_analysis
  model --> artifacts[models/artifacts]
  model --> rollup[models/rollup]
  model -->|domain types| sch_analysis
  model -.->|lazy| bundle[models/onnx_bundle]
  model -.->|lazy| runtime[models/onnx_runtime]
  runtime -->|private _Manifest, _TensorSpec, _TransformSpec| bundle
  bundle --> artifacts
  bundle -->|domain types| sch_analysis
  rollup -->|Taxon| sch_analysis
  model -.->|import side effect: LOAD_TRUNCATED_IMAGES| sv_images
  linkStyle 6,7,8,10,15,18,24,28 stroke:#d33,stroke-width:2px
  linkStyle 21,26,27 stroke:#e90,stroke-width:2px
```

### Current class hierarchy

Depth 3 (`ModelBase` → role base → backend class), and every backend class has a second parent (a mixin) with a cooperative `**kwargs` constructor.

```mermaid
classDiagram
  ModelBase~T~ <|-- DetectorBase
  ModelBase~T~ <|-- ClassifierBase
  DetectorBase <|-- YoloDetector
  DetectorBase <|-- OnnxDetector
  DetectorBase <|-- SpeciesnetDetector
  ClassifierBase <|-- YoloClassifier
  ClassifierBase <|-- OnnxClassifier
  ClassifierBase <|-- SpeciesnetClassifier
  _UltralyticsMixin <|-- YoloDetector
  _UltralyticsMixin <|-- YoloClassifier
  _OnnxModelMixin <|-- OnnxDetector
  _OnnxModelMixin <|-- OnnxClassifier
  _SpeciesnetSdkMixin <|-- SpeciesnetDetector
  _SpeciesnetSdkMixin <|-- SpeciesnetClassifier
  ClassifierBase *-- TaxonomyRollup
  _OnnxModelMixin ..> OnnxBundle
  _OnnxModelMixin ..> OnnxRunner
```

## 2. Findings

Ranked by severity. Paths are under `src/ml_pipeline/` unless they start with `tests/`.

### High

- **F1. `models/model.py` is a monolith (988 lines).** It holds the base classes, all three backends, the config reader and factory, a transform DSL, and Hub download: six jobs in one module (single responsibility). Adding a backend means editing existing code instead of only adding a module (open-closed): this file, in at least two places (the classes and the `match` in `model_class_of`, `model.py:946`). Importing any model imports ultralytics and the SpeciesNet SDK (`model.py:31-36`), whether or not they are configured.
- **F2. `ModelBase.__init__` imposes one policy that two of three backends fight** (`model.py:259-279`). It requires `preprocessing` and the `model_path`/`hf_*` source keys for everyone. ONNX passes `preprocessing=None` and then overwrites `transform`, `weights` and `card` after the base computed them (`model.py:563-573`). SpeciesNet refuses `hf_repo` with `NotImplementedError` and requires an empty `preprocessing` (`model.py:664-680`). So the shared constructor fits YOLO only, and the other two backends work around it: they are forced to accept parameters they do not use (interface segregation), and code written against `ModelBase` cannot rely on what it promises, such as `hf_repo` being a valid source (Liskov substitution). It also forces the "validate before `super().__init__`" ordering rule (`model.py:240`).
- **F3. Config validation is scattered.** See the table in section 3: the same input is checked in up to three places, with different error types per backend for the same mistake (`TypeError`, `ValueError`, `NotImplementedError`). Config errors and load errors therefore cannot be told apart: `build_session` catches five exception families (`services/session.py:170`), which also cover genuine load failures (missing files, SDK downloads). Centralizing makes config errors one type; the load-error handling stays.
- **F4. Hidden global coupling through an import side effect.** Importing the SpeciesNet SDK sets `PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True` process-wide, and `load_image` relies on it (`services/images.py:14-16`). Truncated-image behaviour of the analysis stem depends on an import in the backend stem. This also blocks lazy backend imports: with SpeciesNet imported only when configured, truncated images would load or fail depending on the configured backend.
- **F5. Mixins with multiple inheritance and temporal coupling.** Three mixins × two roles, cooperative `**kwargs` constructors, MRO-dependent `super()` chains. `classes` is set before `super().__init__` for YOLO and ONNX (`model.py:518`, `:599`) but after it for SpeciesNet (`model.py:850`), so `ClassifierBase` cannot rely on it during construction.
- **F13. Silent default in the analysis pipeline.** `CLASSIFIED_CLASS = "animal"` (`services/analysis.py:12`) is hard-coded, while a detector `label_map` may rename labels. A config that renames `animal` silently disables species classification, the service's main output, with no error anywhere.

### Medium

- **F6. Core domain types live in the API schema module.** `Taxon`, `ModelInfo`, `BoundingBox`, `Detection` and `Classification` (`schemas/analysis.py:24-78`) are used by the models, the rollup and the ONNX bundle, so backends depend on the API layer. It also creates the sibling edge `schemas/session` → `schemas/analysis`.
- **F7. Pass-through services and a sibling import.** `services/detection.py` and `services/classification.py` only call `predict` and drop the probabilities: one extra hop each. `services/analysis.py` imports `services/session.py` only to get two attributes of `Session` (`analysis.py:9`).
- **F8. Entry reaches into the backend monolith.** `api/routes.py:8` imports `WeightsDownloadError` from `models/model.py`, which re-exports it from `models/artifacts.py`: a skipped layer and two hops.
- **F9. Private cross-import.** `models/onnx_runtime.py:15` imports `_Manifest`, `_TensorSpec` and `_TransformSpec` from `models/onnx_bundle.py`.
- **F10. Two Hub download paths.** `model.py:145-152` and `onnx_bundle.py:131-135` each call `hf_hub_download` and wrap its errors in `WeightsDownloadError`. *DRY.* The source rules differ legitimately (ONNX requires a pinned commit); the download itself does not.
- **F11. Two torchvision transform DSLs with different rules.** `build_transform` (`model.py:50`) matches names case- and underscore-insensitively and takes kwargs only. `onnx_runtime._build_transform` (`onnx_runtime.py:18`) needs exact class names and takes args, kwargs and decoded dtypes. Config authors face two naming rules. *DRY.*
- **F12. Global settings read inside a feature.** `config.py:19` creates `settings` at import (a module-level variable, against AGENTS.md), and `services/session.py:191` reads it by attribute-name string (`getattr(settings, variable)`). The session stem depends on process environment; tests have to monkeypatch a global.

### Low

- **F14. Loading and construction are fused.** The constructors download and load the artifacts themselves, so tests can swap the SpeciesNet SDK only by monkeypatching module globals that `_construct_sdk` looks up at call time (`model.py:690`; see T4). With a separate `from_config` step (P3), tests construct a model around a stub directly.
- **F15. `predict` returns data production does not use.** `predict` returns `(probabilities, payload)`, but both production callers drop the probabilities (`services/detection.py:20`, `services/classification.py:20`). Only tests use them. See D1.

### Tests (structure)

- **T1.** `tests/test_model.py` (1685 lines) covers three backends, transforms, configs and the Hub. Every subagent touching one backend pays for reading the others.
- **T2.** `tests/test_onnx_models.py` duplicates the bundle writer (`_write_bundle`, line 19, vs `tests/tiny_models.py:12` `write_bundle`) and contains a session/API test (line 229) that imports `app` and `build_session`.
- **T3.** `tests/test_detection.py` tests the pass-through wrappers of F7.
- **T4.** SpeciesNet stubs are installed by monkeypatching module globals (`ml_pipeline.models.model.SpeciesNetClassifier`), which ties the tests to the module layout.

## 3. Validation: checked more than once

Done in P4: each input below is now checked once. The backend config classes live in the backend stems (`backends/{yolo,speciesnet}.py`, `backends/onnx/models.py`; the shared weights-file base in `core/weights.py`), and `registry.ModelRegistry` is the static table of the last row, which gives the role before the backend is imported (done in P5a).

The target column names modules of the proposed layout (section 4); none of them exist yet.

| Input | Checked today | Target: checked once, at |
|---|---|---|
| `conf_limit` | `ModelBase` (`model.py:271`), `_OnnxModelMixin` (`:558`), `SpeciesnetDetector` (`:752`, plus the 0.01 floor) | Config model field in `core/config.py`, in pydantic strict mode (today `"0.5"` and `True` are rejected; lax mode would accept them), range [0, 1]. The SpeciesNet detector config narrows it to [0.01, 1]. |
| `info` | `_validated_info` with a hand-written extra-key check (`model.py:186`); the ONNX manifest has its own `_ModelInfo` (`onnx_bundle.py:23`) | A config-side info type with `extra="forbid"`, declared only by the YOLO and SpeciesNet configs. It stays separate from the API `ModelInfo`, so the OpenAPI schema is unchanged. ONNX configs have no `info` key (it comes from the manifest), so it must not sit on the shared base config. The manifest keeps its stricter type: a different contract, not a duplicate. |
| `preprocessing` | `build_transform` type checks (`model.py:72`), `_check_speciesnet_args` (`model.py:677`) | Structure (mapping of names to kwargs mappings, known transform names) in the backend's config model: YOLO takes a mapping, SpeciesNet only an empty one, ONNX has no such key. Construction (bad kwargs surface only there) happens once in `from_config`, without re-checking the structure. |
| Weights source | `resolve_weights` argument checks (`model.py:108-152`), `_BundleSource.select` (`onnx_bundle.py:107`), the SpeciesNet `hf_repo` refusal (`model.py:673`) | Each backend's config model, with its own rule. YOLO: `model_path`, or `hf_repo` + `hf_filename` (+ optional `hf_revision`). ONNX: `bundle_path`, or `hf_repo` + a 40-hex `hf_revision`. SpeciesNet: `model_path` with its default; `hf_repo` stays declared and is refused by a validator, so its helpful message survives (an undeclared key would only give pydantic's generic "extra inputs" message). |
| `label_map` | `_validated_label_map` (`model.py:199`); key check against the model's labels after loading (`model.py:333`) | Shape and values: `DetectorConfig` field. The key check needs the loaded model, so it stays once, in `from_config`. |
| ONNX detector labels | Manifest validator (all strings, `onnx_bundle.py:91`), then `_validated_labels` (non-empty, unique, `model.py:213`) | The manifest validator, extended with the non-empty and unique checks, validated once at manifest parse. |
| Classifier taxonomy | YOLO: `_set_classes` type and empty checks plus `Taxon.model_validate` (`model.py:397-409`). ONNX: the manifest validates `Taxon`, then `_set_classes` validates the same objects again (`model.py:409`). Gap check in the `TaxonomyRollup` constructor. SpeciesNet: parsed into `Taxon`, then `_set_classes` again. | A core `Taxonomy` type (non-empty, gap-free list of `Taxon`), validated once where the taxonomy enters: the YOLO config, the ONNX manifest, the SpeciesNet label parse. `Classifier` and `TaxonomyRollup` trust it. |
| Model type and role | `session._check_kind` (`services/session.py:142`) and `build_model` both call `model_class_of` | One lookup in the registry's static table, which gives the role without importing the backend. A swapped config still fails before any download or heavy import. |

Stays as it is:

- **Checks after loading, once per build:** YOLO task and class count, `label_map` keys, SpeciesNet crop-model type and unique label lines, the ONNX graph against its manifest.
- **Per-call contract checks:** the `predict` image type and mode, the ONNX output ranges and probability sum, the `OnnxRunner` tensor shapes.

## 4. Proposed layout

### Layers

| Layer | Packages | Rule |
|---|---|---|
| **Entry** | `main.py`, `config.py`, `registry.py`, `api/` | Wires everything together. Reads settings, maps errors to HTTP, picks backends and hands the lookup to the session. |
| **Features** | `analysis/` (analyze endpoint), `session/` (session endpoint), `backends/` (one stem per backend) | Parallel stems. Each imports only `core` and its own modules; a feature owns its response schema (`analysis/schemas.py`, `session/schemas.py`). |
| **Core** | `core/` | Shared vocabulary and abstractions. Imports nothing from the layers above. |

Why these stems:

- **Backends** (YOLO, ONNX, SpeciesNet) are the stems that grow: a new model family is a new stem. Each backend serves both roles (detector and classifier) and shares its loading code between the two, so a stem per backend keeps that sharing inside the stem. Stems per role would make every backend span two stems.
- **Endpoints** (`analysis`, `session`) use the models only through the core `Detector`/`Classifier` abstractions, so they never import a backend.
- **`registry.py`** is the composition root: the only module that knows all backends. It is a static table (type name → module, class, role), so the role check needs no import; a backend module is imported only to build a model. It belongs to the entry layer, and the routes pass its lookup function to `build_session`.

Refinement of the target rule: every layer may use `core` directly (types, errors). A "skipped layer" means reaching past a feature into another feature's internals, as `api/routes.py` does today with `models/model.py`.

### Files

Every module of the target layout, and where its code comes from. The packages `models/`, `schemas/` and `services/` disappear.

| File | Layer | Contents | Status |
|---|---|---|---|
| `main.py` | entry | app, health; creates `Settings` | changed — done (P2) |
| `config.py` | entry | `Settings` class only | changed (no instance at import) — done (P2) |
| `registry.py` | entry | static table: type name → module, class, role; imports a backend only to build it | new; replaces `model_class_of` and `build_model` in `models/model.py` — done (P5a) |
| `api/routes.py` | entry | endpoints, HTTP error mapping; passes the registry lookup to `build_session` | changed — done (P2; registry lookup done (P5a)) |
| `api/schemas.py` | entry | `AnalyzeRequest`, `SessionRequest` | new; from `schemas/analysis.py` and `schemas/session.py` — done (P1) |
| `analysis/pipeline.py` | feature | `analyze_images(paths, detector, classifier, watch_folder)` | from `services/analysis.py`; absorbs `services/detection.py` and `services/classification.py` — done (P2) |
| `analysis/images.py` | feature | `load_image` (sets the truncated-image policy itself, D3), `crop` | from `services/images.py` — done (P2) |
| `analysis/schemas.py` | feature | `ImageResult`, `AnalyzeResponse` | from `schemas/analysis.py` — done (P2) |
| `session/session.py` | feature | `Session`, `ConfigSource` (today's session `ModelConfig`), `build_session(sources, lookup)` | from `services/session.py` — done (P2; registry lookup done (P5a)) |
| `session/schemas.py` | feature | `SessionInfo`, `DetectorCard`, `ClassifierCard` | from `schemas/session.py` — done (P2) |
| `backends/yolo.py` | feature | `YoloDetector`, `YoloClassifier`, their config models | from `models/model.py` — done (P5a) |
| `backends/speciesnet.py` | feature | `SpeciesnetDetector`, `SpeciesnetClassifier`, their config models, label parsing | from `models/model.py` — done (P5a) |
| `backends/onnx/manifest.py` | feature | manifest records, public within the stem | from `models/onnx_bundle.py` — done (P5a) |
| `backends/onnx/bundle.py` | feature | bundle source and loading | from `models/onnx_bundle.py` — done (P5a) |
| `backends/onnx/runtime.py` | feature | `OnnxRunner` | from `models/onnx_runtime.py` — done (P5a) |
| `backends/onnx/models.py` | feature | `OnnxDetector`, `OnnxClassifier`, their config models | from `models/model.py` — done (P5a) |
| `core/types.py` | core | `ModelInfo`, `BoundingBox`, `Taxon`, `Classification`, `Detection`; `Taxonomy` | from `schemas/analysis.py`; `Taxonomy` new — done (P1; `Taxonomy` done (P4)) |
| `core/config.py` | core | `ModelConfig` (type, conf_limit), `DetectorConfig` (+ label_map), `ClassifierConfig`, `InfoConfig` | new; replaces the `_validate*` helpers in `models/model.py` — done (P4) |
| `core/detector.py` | core | `Detector` ABC: `predict` template, thresholding, sorting, label_map | from `DetectorBase` in `models/model.py` — done (P3) |
| `core/classifier.py` | core | `Classifier` ABC: `predict` template, step 1 + rollup | from `ClassifierBase` in `models/model.py` — done (P3) |
| `core/rollup.py` | core | `TaxonomyRollup` | from `models/rollup.py` — done (P1) |
| `core/hub.py` | core | `download(repo, filename, revision) -> Path` | new; merges the downloads in `models/model.py` and `models/onnx_bundle.py` — done (P1) |
| `core/transforms.py` | core | torchvision v2 name resolution, shared by YOLO and ONNX | new; merges code from `models/model.py` and `models/onnx_runtime.py` — done (P5a) |
| `core/weights.py` | core | `WeightsFileConfig`, `resolve_weights`, `make_meta`, shared by YOLO and SpeciesNet | from `models/model.py` — done (P5a) |
| `core/model_type.py` | core | `ModelType`: module, class name and role of a model type, and `load` | new — done (P5a) |
| `core/errors.py` | core | `WeightsDownloadError` | from `models/artifacts.py` — done (P1) |

### Target import graph

```mermaid
flowchart TD
  subgraph entry
    main --> routes[api/routes]
    main --> config
    routes --> api_schemas[api/schemas]
    routes --> registry
  end
  subgraph features
    analysis[analysis/*]
    session[session/*]
    yolo[backends/yolo]
    speciesnet[backends/speciesnet]
    onnx[backends/onnx/*]
  end
  routes -->|calls, response schemas| analysis
  routes -->|calls with registry lookup, response schemas| session
  registry -.->|lazy| yolo
  registry -.->|lazy| speciesnet
  registry -.->|lazy| onnx
  analysis --> core[core/*]
  session --> core
  yolo --> core
  speciesnet --> core
  onnx --> core
  api_schemas --> core
```

### Target class hierarchy

Two independent trees of depth 1; backend sharing within a stem uses private module functions instead of mixins. The shared fields of both roles (`info`, `conf_limit`, `weights`, `card`) sit in one small `ModelMeta` value held by composition.

```mermaid
classDiagram
  Detector <|-- YoloDetector
  Detector <|-- OnnxDetector
  Detector <|-- SpeciesnetDetector
  Classifier <|-- YoloClassifier
  Classifier <|-- OnnxClassifier
  Classifier <|-- SpeciesnetClassifier
  Detector *-- ModelMeta
  Classifier *-- ModelMeta
  Classifier *-- TaxonomyRollup
  OnnxDetector *-- OnnxRunner
  OnnxClassifier *-- OnnxRunner
  class Detector {
    +meta: ModelMeta
    +labels
    +predict(image)
    #_raw_boxes(image)*
  }
  class Classifier {
    +meta: ModelMeta
    +taxonomy: Taxonomy
    +predict(image)
    #_probabilities(image)*
  }
```

Construction and loading are separate:

- **`from_config(config)`** is a classmethod on each backend class. It loads the artifacts, runs the checks that need the loaded model (once), and calls the constructor.
- **The constructor** only takes ready objects (meta, runtime, taxonomy).
- **The hot path** is `predict`: check the image, call the backend's raw inference, then apply the shared postprocessing in core.

### Remaining cross-edges

| Edge | Reason |
|---|---|
| `registry` → each backend (lazy) | The composition root must know the concrete backends; lazy import keeps unconfigured backends unloaded. |
| `api/routes` → `analysis`, `session` | Entry → feature, including the features' response schemas. |
| `api/routes` → `registry` → `session` (as an injected lookup function) | The session must resolve type names without importing the registry. |
| Every layer → `core` | Shared vocabulary and abstractions. |
| Inside `backends/onnx/`: `models` → `runtime`, `bundle` → `manifest`, `runtime` → `manifest` | Private to one stem; `manifest.py` makes the records public within the stem (fixes F9). |

## 5. Refactoring plan

Every phase keeps the HTTP status codes, the config keys and the lazy ONNX Runtime import unchanged, follows the AGENTS.md workflow, and can be merged on its own. Error `detail` texts may change where noted (D6).

| Phase | Change | Fixes | Tests touched |
|---|---|---|---|
| **P1. Core extraction** | Create `core/types.py` (domain types moved from `schemas/analysis.py`), `core/errors.py`, `core/hub.py` (one download function for both callers), `core/rollup.py`. Response schemas move to their features, request schemas to `api/schemas.py`. | F6, F8, F10 | Import paths. The 502 tests keep asserting the repository name, which the unified download message must contain. |
| **P2. Flat services** | Create `analysis/` with `analyze_images(paths, detector, classifier, watch_folder)` calling `predict` directly, plus `images.py`, whose `load_image` sets the truncated-image policy itself (D3). Delete the two wrappers. The session gets its config paths from the entry layer; `Settings` is created in `main`. Rename the session `ModelConfig` to `ConfigSource`. | F4, F7, F12, F13 (per D4) | `test_detection.py` → `test_analysis.py`; `test_session.py`; `test_main.py` (env handling; the "no model configured" message keeps the env-variable name); `test_images.py` (path; the truncated-JPEG test then passes without depending on the SpeciesNet import). |
| **P3. Composition** | `core/detector.py` and `core/classifier.py` with the `predict` template and the shared postprocessing, plus `ModelMeta`. Each backend gets `from_config(**config)`, which loads the artifacts, runs the checks that need the loaded model, and calls a constructor that takes ready objects. Mixins become private module functions. | F2, F5, F14 | Model tests mostly unchanged; SpeciesNet tests construct models around a stub instead of monkeypatching module globals (T4). |
| **P4. Config validated once** | `core/config.py`, one config model per backend (still in `model.py`), the core `Taxonomy` type. The session validates the config once and passes the config object to `from_config`. Remove the `_validate*` helpers. Constructors stay as P3 left them. | F3, section 3 | Config error tests (exception types and messages, D6). The 422 status tests stay unchanged. |
| **P5a. Backend stems: source** (done) | Split into `backends/yolo.py`, `backends/speciesnet.py` and `backends/onnx/{manifest,bundle,runtime,models}.py`; `registry.py` as a static table; `core/transforms.py` for the shared resolver (D2). Add a test that building a session for one backend does not import the other backends' libraries. | F1, F9, F11 | Import paths; new registry (lazy-import) and transform tests. |
| **P5b. Backend stems: tests** (done, reviewed) | Split the model tests per stem and reorganise the test helpers. | F1 | Split `test_model.py` per stem (T1); merge `test_onnx_models.py` into the ONNX tests and move its session test to the API tests (T2); fold T3; replace the helper modules `tests/service_support.py`, `tests/taxonomy_support.py` and `tests/tiny_models.py` with the package `tests/support/` (helper classes and strategies), with the shared fixtures in `tests/conftest.py`. |
| **P6. Payload-only `predict`** (done, reviewed) | `predict` returns only the detections or classifications. Tests read probabilities from the payload: detection confidences are the kept scores, and at `conf_limit` 0 the classifications list every class with its probability. | F15 | About 26 `predict` call sites in `test_model.py` that use the probabilities. |
| **P7. Enforce (if D5)** | `import-linter` contracts for the layers, in pre-commit. | Keeps the shape | None. |

Order constraints:

- P2 before P5: lazy backend imports change truncated-image behaviour unless `load_image` sets the policy itself.
- P3 before P4: constructors are rewritten once (P3); P4 only changes what `from_config` receives.
- P6 last among the code phases: it touches the most test lines and is independent of the structure.

## 6. Decisions

All decided by the human:

| Decision | Outcome |
|---|---|
| D1 | Payload-only `predict` (phase P6). |
| D2 | One shared resolver: name matching, abstract-class rejection, dtype and interpolation decoding; argument forms stay per config key. |
| D3 | `load_image` sets `LOAD_TRUNCATED_IMAGES` itself. |
| D4 | Option (b): session build fails with 422 when the detector's output labels lack `animal`. |
| D5 | Add `import-linter`, run in pre-commit (phase P7). |
| D6 | Accepted: status codes stay; error types and `detail` texts may change, keeping env-variable names, repository names and offending keys. |

The options as they were presented:


- **D1. `predict` return value.** Today it returns `(probabilities, payload)`, and production drops the probabilities. *Recommended:* payload only, as a separate phase (P6). Tests then check behaviour through the payload, without protected hooks. The cost is about 26 changed test call sites, and the model contract documented in the README changes. The alternative is to keep the tuple.
- **D2. One transform resolver.** The two DSLs differ in name matching, argument forms (kwargs only vs args and kwargs), dtype and interpolation decoding, and rejection of abstract classes. *Recommended:* one shared resolver for name matching (case- and underscore-insensitive), abstract-class rejection, and dtype/interpolation decoding. The argument forms stay as each config key defines them (YOLO: mapping of kwargs; ONNX manifest: list with `args` and `kwargs`). Existing manifests stay valid, and they start accepting the looser spellings.
- **D3. Truncated images.** *Recommended:* `load_image` sets `LOAD_TRUNCATED_IMAGES` itself, so behaviour stays as it is today regardless of the configured backend or import order. The alternative is to reject truncated images, which changes behaviour.
- **D4. Classified detection label.** Only detections labelled `animal` are classified. A `label_map` that renames `animal`, or a detector without such a label (e.g. stock YOLO COCO weights without a `label_map`), silently classifies nothing. `test_analyze_uses_the_current_session` (`tests/test_main.py:126`) uses exactly that effect to observe a session swap. *Options:* (a) keep it and document it; (b) make session build fail with a 422 when the detector's output labels lack `animal`, adapting that test. Recommended: (b), since a session that can never classify is almost certainly a config mistake.
- **D5. `import-linter`** as a new dev dependency, run in pre-commit, to enforce the layers.
- **D6. Error types and texts.** After P4, config errors are pydantic `ValidationError`s (a `ValueError`) where some are `TypeError`s or `NotImplementedError`s today, and the 422 `detail` text changes accordingly (today e.g. "ValueError: conf_limit must be in [0, 1]"). P1 unifies the two download messages in the 502 `detail`. Status codes stay. Messages keep the facts clients and tests rely on: the env-variable name, the repository name, the offending key. *Recommended:* accept.
