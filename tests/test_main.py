"""Tests for the ML Pipeline HTTP API, run with the tiny service models."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ml_pipeline.main
from ml_pipeline.config import Settings
from ml_pipeline.main import create_app, main
from tests.support.tiny_models import TinyClassifier, TinyDetector

CONFIGS_DIR = Path(__file__).parents[1] / "configs"


def _fresh_client(
    detector_config: Path | None,
    classifier_config: Path | None,
    watch_folder: Path = Path("/data/images"),
) -> TestClient:
    """A test client of a new app without models, with the given env settings."""
    settings = Settings(
        _env_file=None,
        DETECTOR_CONFIG=detector_config,
        CLASSIFIER_CONFIG=classifier_config,
        WATCH_FOLDER_DOCKER=watch_folder,
    )
    return TestClient(create_app(settings))


@pytest.fixture
def client(service_configs) -> TestClient:
    """A test client of an app without models, whose env settings name the tiny-model configs."""
    return _fresh_client(*service_configs)


@pytest.fixture
def served_images(client, watch_folder) -> Path:
    """The watch folder the API reads image paths from (the setting is read at request time)."""
    client.app.state.settings.WATCH_FOLDER_DOCKER = watch_folder
    return watch_folder


def test_health_endpoint(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint_points_to_docs_and_health(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "service": "ml-pipeline",
        "docs": "/docs",
        "health": "/health",
    }


# ------------------------------------------------------------------------------- analyze


def test_analyze_endpoint(client, served_images, tiny_service, image_files) -> None:
    """The response has the README shape: one result per path in order, both models,
    labelled detections, classifications only for animals, and no `error` key."""
    names = ["a.png", "b.png"]
    for name in names:
        image_files.write_two_colour_image(served_images / name)

    response = client.post("/api/v1/analyze", json={"image_paths": names})

    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["image_path"] for r in results] == names
    result = results[0]
    assert set(result) == {
        "image_path",
        "detection_model",
        "classification_model",
        "detections",
    }
    assert result["detection_model"] == tiny_service.DETECTOR_INFO
    assert result["classification_model"] == tiny_service.CLASSIFIER_INFO
    animal, human = result["detections"]
    assert set(animal) == {"detected_class", "confidence", "bbox", "classifications"}
    assert animal["detected_class"] == "animal"
    assert animal["confidence"] == pytest.approx(0.9)
    assert animal["bbox"] == tiny_service.ANIMAL_BOX
    (classification,) = animal["classifications"]
    assert {
        key: classification[key] for key in tiny_service.RED_TAXON
    } == tiny_service.RED_TAXON
    assert set(classification) == {
        "kingdom",
        "phylum",
        "class_name",
        "order",
        "family",
        "genus",
        "species",
        "common_name",
        "confidence",
    }
    assert human["detected_class"] == "human"
    assert human["bbox"] == tiny_service.HUMAN_BOX
    assert human["classifications"] == []


@pytest.mark.parametrize(
    "image_path", ["image.png", "./images/image.png", "hd-zoo-01/a.png"]
)
def test_analyze_endpoint_reads_relative_paths_from_the_watch_folder(
    client, served_images, image_path, image_files
) -> None:
    """Relative paths are accepted and echoed exactly as sent."""
    target = served_images / image_path
    target.parent.mkdir(parents=True, exist_ok=True)
    image_files.write_two_colour_image(target)

    response = client.post("/api/v1/analyze", json={"image_paths": [image_path]})

    assert response.status_code == 200
    (result,) = response.json()["results"]
    assert result["image_path"] == image_path
    assert len(result["detections"]) == 2


def test_analyze_endpoint_leaves_out_unreadable_images(
    client, served_images, image_files
) -> None:
    """A missing image is left out of the results; the request still succeeds."""
    image_files.write_two_colour_image(served_images / "good.png")

    response = client.post(
        "/api/v1/analyze", json={"image_paths": ["missing.jpg", "good.png"]}
    )

    assert response.status_code == 200
    (analysed,) = response.json()["results"]
    assert analysed["image_path"] == "good.png"
    assert len(analysed["detections"]) == 2


@pytest.mark.parametrize(
    "bad_path", ["/abs/a.png", "", "../outside.png", "good\u0000.png"]
)
def test_analyze_endpoint_skips_paths_it_may_not_read(
    client, served_images, tmp_path, bad_path, image_files
) -> None:
    """An absolute (even existing), escaping, empty or NUL-containing path is not a 422: it is
    left out and the rest of the batch is analysed."""
    image_files.write_two_colour_image(served_images / "good.png")
    absolute = str(image_files.write_two_colour_image(tmp_path / "elsewhere.png"))

    response = client.post(
        "/api/v1/analyze", json={"image_paths": [bad_path, absolute, "good.png"]}
    )

    assert response.status_code == 200
    assert [r["image_path"] for r in response.json()["results"]] == ["good.png"]


def test_analyze_endpoint_without_readable_images_gives_empty_results(
    client, served_images
) -> None:
    """When nothing can be read the answer is still 200 with an empty list."""
    response = client.post(
        "/api/v1/analyze", json={"image_paths": ["missing.jpg", "/abs/a.png"]}
    )

    assert response.status_code == 200
    assert response.json() == {"results": []}


def test_analyze_endpoint_rejects_empty_list(client) -> None:
    response = client.post("/api/v1/analyze", json={"image_paths": []})
    assert response.status_code == 422


def test_analyze_endpoint_rejects_single_path(client) -> None:
    response = client.post("/api/v1/analyze", json={"image_path": "/fake/a.jpg"})
    assert response.status_code == 422


def test_apps_read_only_their_own_watch_folder(
    service_configs, tmp_path, image_files
) -> None:
    """Two apps with different watch folders do not share settings: an image that exists only
    in folder A is analysed by app A and left out by app B."""
    folder_a, folder_b = tmp_path / "a", tmp_path / "b"
    folder_a.mkdir()
    folder_b.mkdir()
    image_files.write_two_colour_image(folder_a / "only_in_a.png")
    client_a = _fresh_client(*service_configs, folder_a)
    client_b = _fresh_client(*service_configs, folder_b)
    request = {"image_paths": ["only_in_a.png"]}

    results_a = client_a.post("/api/v1/analyze", json=request).json()["results"]
    results_b = client_b.post("/api/v1/analyze", json=request).json()["results"]

    assert len(results_a) == 1
    assert results_b == []


def test_main_serves_the_module_app_on_its_configured_port(monkeypatch) -> None:
    """`main()` runs uvicorn with the module-level app, on that app's port."""
    app = create_app(Settings(_env_file=None, ML_PIPELINE_PORT=8123))
    monkeypatch.setattr(ml_pipeline.main, "app", app)
    calls = []
    monkeypatch.setattr(
        "uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    main()

    ((args, kwargs),) = calls
    assert args == (app,)
    assert kwargs["port"] == 8123


# ------------------------------------------------------------------------ model loading


def _record_builds(monkeypatch) -> list[type]:
    """Record the class of every tiny model built from a config while the test runs."""
    builds = []
    for model_class in (TinyDetector, TinyClassifier):
        build = model_class.from_config

        def record(cls, config, build=build):
            builds.append(cls)
            return build(config)

        monkeypatch.setattr(model_class, "from_config", classmethod(record))
    return builds


def test_models_are_built_on_the_first_request_and_reused(
    client, served_images, monkeypatch
) -> None:
    """No model is built before a request needs one; both are then built once for all requests."""
    builds = _record_builds(monkeypatch)
    request = {"image_paths": ["missing.jpg"]}

    client.get("/health")
    assert builds == []
    client.post("/api/v1/analyze", json=request)
    client.post("/api/v1/analyze", json=request)

    assert builds == [TinyDetector, TinyClassifier]


@pytest.mark.parametrize("variable", ["DETECTOR_CONFIG", "CLASSIFIER_CONFIG"])
def test_analyze_without_a_model_setting_fails_naming_it(client, variable) -> None:
    """An unset model setting is an error that names the environment variable."""
    setattr(client.app.state.settings, variable, None)

    with pytest.raises(RuntimeError, match=variable):
        client.post("/api/v1/analyze", json={"image_paths": ["a.png"]})


def test_failed_model_build_is_retried_on_the_next_request(
    client, served_images, monkeypatch, image_files
) -> None:
    """A model that cannot be built (here once, in the classifier) makes the request fail with
    500; nothing is kept, so the next request builds the models again."""
    image_files.write_two_colour_image(served_images / "image.png")
    request = {"image_paths": ["image.png"]}
    # only the response matters here, as a real server would send it
    server = TestClient(client.app, raise_server_exceptions=False)

    def fail_to_build(cls, config):
        raise OSError("weights download failed")

    with monkeypatch.context() as broken:
        broken.setattr(TinyClassifier, "from_config", classmethod(fail_to_build))
        assert server.post("/api/v1/analyze", json=request).status_code == 500
    response = server.post("/api/v1/analyze", json=request)

    assert response.status_code == 200
    (result,) = response.json()["results"]
    assert result["detections"]


def test_analyze_runs_the_models_of_the_configs_in_the_settings(
    client, served_images, tiny_service, tmp_path, image_files
) -> None:
    """The models are those of the config files the settings name when they are first needed."""
    human_only = [[*tiny_service.HUMAN_BOX.values(), 0.8, 1.0]]
    client.app.state.settings.DETECTOR_CONFIG = tiny_service.write_detector_config(
        tmp_path / "human_detector", human_only
    )
    image_files.write_two_colour_image(served_images / "image.png")

    response = client.post("/api/v1/analyze", json={"image_paths": ["image.png"]})

    (result,) = response.json()["results"]
    assert [d["detected_class"] for d in result["detections"]] == ["human"]


# ------------------------------------------------------------------- SpeciesNet (opt-in)


@pytest.mark.speciesnet_integration
def test_speciesnet_baseline_classifies_a_rodent() -> None:
    """The shipped baseline configs (SpeciesNet v4.0.3b detector, v4.0.3a crop classifier)
    find the rodent and classify it as a rodent. Run with RUN_SPECIESNET_INTEGRATION=1."""
    if os.environ.get("RUN_SPECIESNET_INTEGRATION") != "1":
        pytest.skip("Set RUN_SPECIESNET_INTEGRATION=1 to run real SpeciesNet inference")
    client = _fresh_client(
        CONFIGS_DIR / "speciesnet_detector.yaml",
        CONFIGS_DIR / "speciesnet_classifier.yaml",
        Path(__file__).parent / "data",
    )

    response = client.post("/api/v1/analyze", json={"image_paths": ["rodent.jpg"]})

    assert response.status_code == 200
    (result,) = response.json()["results"]
    animals = [d for d in result["detections"] if d["detected_class"] == "animal"]
    assert animals
    orders = {c["order"] for d in animals for c in d["classifications"]}
    assert "rodentia" in orders
