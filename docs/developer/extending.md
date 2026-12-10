# Extending the service

Follow the repository's [test-driven workflow](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/AGENTS.md#workflow) before implementing either extension.

## Add an HTTP endpoint

1. Decide the HTTP method, URL, request fields, response, and error cases. Write tests using FastAPI's `TestClient` and the existing app fixture in [tests/test_main.py](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/tests/test_main.py). For a model-dependent route, use the test service's tiny models.
2. Add any request schema to [api/schemas.py](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/api/schemas.py). Put the response schema with the feature that produces it, following the [analysis](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/analysis/schemas.py) and [session](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/session/schemas.py) examples.
3. Register the handler on the shared `router` in [api/routes.py](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/api/routes.py). Use a path relative to the router since [create_app](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/main.py) mounts it under `/api/v1`. Set the response model and HTTP status on the decorator, and document the handler with a docstring.
4. Delegate analysis or session work to the feature package. Use the existing `CurrentSession` dependency if the route needs the running models and should build a session on first use. A route such as `GET /health` can answer without a session.
5. Check the HTTP response and validation behavior in the tests. Update the [HTTP API reference](../overview/api.md). FastAPI exposes the registered operation through the service's interactive `/docs`.

## Add a model track

1. Write tests for config validation and model predictions. Follow the [existing backend tests](https://github.com/ssciwr/sentinel-rat-ml-pipeline/tree/main/tests) for examples.
2. Add a module or package under `backends/`. For each role you support, subclass `Detector` or `Classifier` and implement `_raw_boxes` or `_probabilities`. The base classes check images and apply the shared filtering and labelling logic. The backend imports `core` and its own modules. See the [backend interfaces](python-api.md#backend-interfaces).
3. Give each backend class a keyword-only constructor that accepts prepared objects and validates them together. Define its `Config` as a subclass of `DetectorConfig` or `ClassifierConfig` and use `type: Literal["<class name>"]`. Validate config keys when parsed so invalid settings fail before downloads. Implement the `from_config` class method to load the artifacts named by the parsed config and call the constructor.
4. Register the role, module name, and class name in [ModelRegistry](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/src/ml_pipeline/registry.py). Add the new backend module to the backend independence contract in [pyproject.toml](https://github.com/ssciwr/sentinel-rat-ml-pipeline/blob/main/pyproject.toml) and run the [architecture checks](architecture.md#architecture-checks).
5. Document the track and its deployment config keys in the [model deployment guide](../overview/model-configs.md).
