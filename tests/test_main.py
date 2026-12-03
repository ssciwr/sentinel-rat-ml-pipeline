"""Tests for the ML Pipeline HTTP API, run with the tiny service models."""

import os
import shutil
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from huggingface_hub import constants as hub_constants

import ml_pipeline.main
from ml_pipeline.config import Settings
from ml_pipeline.main import create_app, main
from tests.support.tiny_models import TinyDetector

CONFIGS_DIR = Path(__file__).parents[1] / "configs"


def _fresh_client(
    detector_config: Path | None,
    classifier_config: Path | None,
    watch_folder: Path = Path("/data/images"),
) -> TestClient:
    """A test client of a new app without a session, with the given env settings."""
    settings = Settings(
        _env_file=None,
        DETECTOR_CONFIG=detector_config,
        CLASSIFIER_CONFIG=classifier_config,
        WATCH_FOLDER_DOCKER=watch_folder,
    )
    return TestClient(create_app(settings))


@pytest.fixture
def client(service_configs) -> TestClient:
    """A test client of an app without a session, whose env settings name the tiny-model configs."""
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


# ------------------------------------------------------------------------------- session


def test_get_session_builds_it_from_the_env_settings_once(
    client, service_configs, tiny_service
) -> None:
    """The first GET builds the session from the env settings; the next GET shows the same one."""
    detector_config, classifier_config = service_configs

    first = client.get("/api/v1/session")
    second = client.get("/api/v1/session")

    assert first.status_code == 200
    body = first.json()
    assert set(body) == {"created_at", "models"}
    detector_card, classifier_card = body["models"]
    assert detector_card["role"] == "detector"
    assert detector_card["type"] == "TinyDetector"
    assert detector_card["info"] == tiny_service.DETECTOR_INFO
    assert detector_card["source"] == str(detector_config)
    assert detector_card["labels"] == ["animal", "human"]
    assert classifier_card["role"] == "classifier"
    assert classifier_card["type"] == "TinyClassifier"
    assert classifier_card["info"] == tiny_service.CLASSIFIER_INFO
    assert classifier_card["source"] == str(classifier_config)
    assert classifier_card["num_classes"] == 3
    assert "num_classes" not in detector_card and "labels" not in classifier_card
    assert second.json() == body


@pytest.mark.parametrize("variable", ["DETECTOR_CONFIG", "CLASSIFIER_CONFIG"])
def test_get_session_without_env_setting_is_unavailable_until_set(
    client, variable
) -> None:
    """Without a session and an env setting, GET /session answers 503 naming the variable;
    once it is set, the next request builds the session."""
    env_settings = client.app.state.settings
    configured = getattr(env_settings, variable)
    setattr(env_settings, variable, None)

    response = client.get("/api/v1/session")
    assert response.status_code == 503
    assert variable in response.json()["detail"]

    setattr(env_settings, variable, configured)
    assert client.get("/api/v1/session").status_code == 200


def test_analyze_without_env_setting_is_unavailable(
    client, served_images, image_files
) -> None:
    """/analyze needs the session, too: without a classifier setting it answers 503."""
    client.app.state.settings.CLASSIFIER_CONFIG = None
    image = image_files.write_two_colour_image(served_images / "image.png").name

    response = client.post("/api/v1/analyze", json={"image_paths": [image]})

    assert response.status_code == 503
    assert "CLASSIFIER_CONFIG" in response.json()["detail"]


def test_config_file_that_is_not_utf8_is_unavailable(client, service_configs, tmp_path):
    """A config file in another encoding (here Latin-1 with an umlaut) cannot be read: the lazy
    build answers 503."""
    detector_config, _ = service_configs
    latin1_config = tmp_path / "detector_latin1.yaml"
    latin1_config.write_bytes(
        detector_config.read_text()
        .replace("TinyDetector", "TínyDetector")
        .encode("latin-1")
    )
    client.app.state.settings.DETECTOR_CONFIG = latin1_config

    response = client.get("/api/v1/session")

    assert response.status_code == 503
    assert "UnicodeDecodeError" in response.json()["detail"]


def test_lazy_session_with_missing_config_file_is_unavailable(client, tmp_path) -> None:
    """A configured config file that does not exist makes the lazy build fail with 503."""
    client.app.state.settings.DETECTOR_CONFIG = tmp_path / "missing.yaml"
    response = client.get("/api/v1/session")
    assert response.status_code == 503
    assert response.json()["detail"]


def test_session_whose_model_fails_to_build_is_unavailable(client, monkeypatch) -> None:
    """Readable configs whose model cannot be built (here the weights download fails) make the
    lazy build answer 503 with the reason."""

    def fail_to_build(cls, config):
        raise OSError("weights download failed")

    monkeypatch.setattr(TinyDetector, "from_config", classmethod(fail_to_build))

    response = client.get("/api/v1/session")

    assert response.status_code == 503
    assert "OSError: weights download failed" in response.json()["detail"]


@pytest.fixture
def offline_hub(monkeypatch, tmp_path) -> Path:
    """Run the actual Hub client against an isolated, empty offline cache."""
    cache = tmp_path / "hub"
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    return cache


def _install_pinned_weights(cache: Path, values: dict, weights: Path) -> None:
    """Populate the isolated cache with the weights file a Hub config selects."""
    repo = values["hf_repo"].replace("/", "--")
    snapshot = cache / f"models--{repo}" / "snapshots" / values["hf_revision"]
    snapshot.mkdir(parents=True)
    shutil.copy(weights, snapshot / values["hf_filename"])


def test_lazy_session_with_failing_hub_download_is_unavailable_until_it_works(
    client, yolo_weights, taxonomy, tmp_path, offline_hub
) -> None:
    """An env config whose Hub download fails makes the lazy build answer 503 for the session
    and for analysis; once the download works, the next request builds the session."""
    weights = yolo_weights("yolo26n-cls.pt")
    values = {
        "type": "YoloClassifier",
        "info": {"name": "hub-classifier"},
        "hf_repo": "org/rodent-models",
        "hf_filename": weights.name,
        "hf_revision": "a" * 40,
        "preprocessing": {},
        "conf_limit": 0.05,
        "classes": taxonomy.placeholder_taxa(1000),  # one entry per ImageNet class
    }
    hub_config = tmp_path / "hub_classifier.yaml"
    hub_config.write_text(yaml.safe_dump(values))
    client.app.state.settings.CLASSIFIER_CONFIG = hub_config

    for response in (
        client.get("/api/v1/session"),
        client.post("/api/v1/analyze", json={"image_paths": ["a.png"]}),
    ):
        assert response.status_code == 503
        assert "org/rodent-models" in response.json()["detail"]

    _install_pinned_weights(offline_hub, values, weights)
    response = client.get("/api/v1/session")
    assert response.status_code == 200
    assert response.json()["models"][1]["weights"] == (
        f"hf:org/rodent-models/{weights.name}@{values['hf_revision']}"
    )


# ------------------------------------------------------------------------ ONNX sessions


def test_lazy_session_from_env_configs_runs_local_onnx_bundles(
    onnx_env_configs, detector_bundle, classifier_bundle
) -> None:
    """Env configs selecting local bundles build a session whose cards name each bundle's graph
    and show its model card."""
    response = _fresh_client(*onnx_env_configs).get("/api/v1/session")

    assert response.status_code == 200
    detector_card, classifier_card = response.json()["models"]
    assert detector_card["type"] == "OnnxDetector"
    assert detector_card["labels"] == ["animal", "person"]
    assert classifier_card["type"] == "OnnxClassifier"
    assert classifier_card["num_classes"] == 2
    for card, bundle in [
        (detector_card, detector_bundle),
        (classifier_card, classifier_bundle),
    ]:
        assert card["weights"] == str(bundle / "export.onnx")
        assert card["card"] == (bundle / "README.md").read_text(encoding="utf-8")


def test_lazy_session_from_env_config_loads_the_pinned_hub_bundle(
    onnx_env_configs, classifier_bundle, offline_hub
) -> None:
    """The model card of a Hub deployment names the graph in its pinned bundle."""
    detector_config, classifier_config = onnx_env_configs
    revision = "a" * 40
    values = {
        "type": "OnnxClassifier",
        "hf_repo": "org/rodent-models",
        "hf_revision": revision,
        "conf_limit": 0.5,
    }
    classifier_config.write_text(yaml.safe_dump(values), encoding="utf-8")
    shutil.copytree(
        classifier_bundle,
        offline_hub / "models--org--rodent-models" / "snapshots" / revision,
    )

    response = _fresh_client(detector_config, classifier_config).get("/api/v1/session")

    assert response.status_code == 200
    classifier_card = response.json()["models"][1]
    assert classifier_card["source"] == str(classifier_config)
    assert classifier_card["weights"] == f"hf:org/rodent-models/export.onnx@{revision}"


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
