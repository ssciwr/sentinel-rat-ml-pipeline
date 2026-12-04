"""Tests for the ML Pipeline HTTP API, run with the tiny service models."""

import os
import shutil
from pathlib import Path

import pytest
import requests
import yaml
from fastapi.testclient import TestClient
from huggingface_hub import constants as hub_constants

import ml_pipeline.main
from ml_pipeline.config import Settings
from ml_pipeline.core.config import read_config
from ml_pipeline.main import create_app, main
from tests.support.tiny_models import TinyDetector
from tests.support.tiny_service import TinyService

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


def test_analyze_uses_the_current_session(
    client, service_configs, served_images, image_files
) -> None:
    """After a new session with a relabelling detector, /analyze runs the new models: the
    `human` box is now `person`, and the `animal` box is still classified."""
    detector_config, _ = service_configs
    image = image_files.write_two_colour_image(served_images / "image.png").name
    uploaded = read_config(detector_config) | {"label_map": {"human": "person"}}

    assert (
        client.post("/api/v1/session", json={"detector": uploaded}).status_code == 200
    )
    (result,) = client.post("/api/v1/analyze", json={"image_paths": [image]}).json()[
        "results"
    ]

    animal, person = result["detections"]
    assert [animal["detected_class"], person["detected_class"]] == ["animal", "person"]
    assert animal["classifications"]
    assert person["classifications"] == []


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


@pytest.fixture
def offline_hub(monkeypatch, tmp_path) -> Path:
    """Run the actual Hub client against an isolated, empty offline cache."""
    cache = tmp_path / "hub"
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    return cache


def _hub_classifier_values() -> dict:
    """The config of an ONNX classifier bundle at a pinned Hub commit."""
    return {
        "type": "OnnxClassifier",
        "hf_repo": "org/rodent-models",
        "hf_revision": "a" * 40,
        "conf_limit": 0.5,
    }


def _install_pinned_bundle(cache: Path, bundle: Path) -> None:
    """Populate the isolated cache with the bundle at the commit the Hub config selects."""
    revision = _hub_classifier_values()["hf_revision"]
    snapshot = cache / "models--org--rodent-models" / "snapshots" / revision
    shutil.copytree(bundle, snapshot)


@pytest.fixture
def editable_configs(client, service_configs, tmp_path) -> tuple[Path, Path]:
    """Copies of the tiny-model configs that the env settings point to, so tests can edit them.

    Depends on `client`, so it always runs after `client` has set the env settings it overrides.
    """
    copies = tuple(
        Path(shutil.copy(config, tmp_path / config.name)) for config in service_configs
    )
    client.app.state.settings.DETECTOR_CONFIG = copies[0]
    client.app.state.settings.CLASSIFIER_CONFIG = copies[1]
    return copies


def _renamed_values(config: Path, name: str) -> dict:
    """The mapping of a config file, with a new model name."""
    values = read_config(config)
    return values | {"info": values["info"] | {"name": name}}


def _rename_model(config: Path, name: str) -> None:
    """Change the model name in a config file."""
    config.write_text(yaml.safe_dump(_renamed_values(config, name)), encoding="utf-8")


def test_post_session_without_body_rebuilds_both_from_the_env_config_files(
    client, editable_configs
) -> None:
    """POST without a body re-reads both env config files: edits since the last session show up."""
    detector_config, classifier_config = editable_configs
    client.get("/api/v1/session")
    _rename_model(detector_config, "edited-detector")
    _rename_model(classifier_config, "edited-classifier")

    response = client.post("/api/v1/session")

    assert response.status_code == 200
    detector_card, classifier_card = response.json()["models"]
    assert detector_card["info"]["name"] == "edited-detector"
    assert classifier_card["info"]["name"] == "edited-classifier"
    assert client.get("/api/v1/session").json() == response.json()


def test_post_session_with_uploaded_config_switches_that_model(
    client, service_configs, editable_configs
) -> None:
    """An uploaded detector config replaces the detector; the omitted classifier is rebuilt from
    its env config file."""
    detector_config, _ = service_configs
    _, env_classifier_config = editable_configs
    client.get("/api/v1/session")
    _rename_model(env_classifier_config, "edited-classifier")
    uploaded = _renamed_values(detector_config, "relabelled-detector")
    uploaded["label_map"] = {"human": "person"}

    response = client.post("/api/v1/session", json={"detector": uploaded})

    assert response.status_code == 200
    detector_card, classifier_card = response.json()["models"]
    assert detector_card["source"] == "request"
    assert detector_card["info"]["name"] == "relabelled-detector"
    assert detector_card["labels"] == ["animal", "person"]
    assert classifier_card["source"] == str(env_classifier_config)
    assert classifier_card["info"]["name"] == "edited-classifier"


def test_post_session_with_both_configs_needs_no_env(service_configs) -> None:
    """With both configs uploaded, the env settings are not needed, even without a session yet."""
    client = _fresh_client(None, None)
    detector_config, classifier_config = service_configs

    response = client.post(
        "/api/v1/session",
        json={
            "detector": read_config(detector_config),
            "classifier": read_config(classifier_config),
        },
    )

    assert response.status_code == 200
    assert [card["source"] for card in response.json()["models"]] == [
        "request",
        "request",
    ]


def _without(values: dict, key: str) -> dict:
    """A copy of a config mapping without one key."""
    return {k: v for k, v in values.items() if k != key}


@pytest.mark.parametrize(
    ("role", "make_config", "named_in_detail"),
    [
        ("detector", lambda det, cls: det | {"type": "ResNet"}, "ResNet"),
        ("detector", lambda det, cls: _without(det, "rows"), "rows"),
        ("detector", lambda det, cls: det | {"batch_size": 4}, "batch_size"),
        ("detector", lambda det, cls: det | {"conf_limit": 2.0}, "conf_limit"),
        (
            "detector",
            lambda det, cls: {
                "type": "OnnxDetector",
                "bundle_path": "/nonexistent/detector",
                "conf_limit": 0.5,
            },
            "/nonexistent/detector",
        ),
        ("detector", lambda det, cls: cls, "detector"),
        ("classifier", lambda det, cls: det, "classifier"),
        (
            "detector",
            lambda det, cls: {
                "type": "SpeciesnetDetector",
                "info": TinyService.DETECTOR_INFO,
                "preprocessing": {},
                "conf_limit": 0.1,
                "hf_repo": "org/speciesnet",
                "hf_filename": "model.pt",
            },
            "a SpeciesNet model is a folder",
        ),
    ],
    ids=[
        "unknown_type",
        "missing_key",
        "unknown_key",
        "invalid_value",
        "missing_weights",
        "classifier_as_detector",
        "detector_as_classifier",
        "speciesnet_from_hf_repo",
    ],
)
def test_post_session_with_invalid_config_is_rejected_and_keeps_the_old_session(
    client, service_configs, role, make_config, named_in_detail
) -> None:
    """An invalid uploaded config gives 422 with a message naming the problem; the running
    session stays."""
    old = client.get("/api/v1/session").json()
    uploaded = make_config(*(read_config(path) for path in service_configs))

    response = client.post("/api/v1/session", json={role: uploaded})

    assert response.status_code == 422
    assert named_in_detail in response.json()["detail"]
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_detector_that_renames_animal_is_rejected(
    client, service_configs
) -> None:
    """Only `animal` detections are classified, so a detector without that label gives 422
    naming it; the running session stays."""
    detector_config, _ = service_configs
    old = client.get("/api/v1/session").json()
    uploaded = read_config(detector_config) | {"label_map": {"animal": "critter"}}

    response = client.post("/api/v1/session", json={"detector": uploaded})

    assert response.status_code == 422
    assert "animal" in response.json()["detail"]
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_gapped_classifier_taxonomy_is_rejected(
    client, service_configs, tiny_service
) -> None:
    """A classifier taxonomy with a gap (class_name and genus, nothing between) gives 422; the
    running session stays."""
    _, classifier_config = service_configs
    old = client.get("/api/v1/session").json()
    gapped = [
        tiny_service.COLOUR_TAXA[0],
        {"class_name": "Mammalia", "genus": "Mus"},
        tiny_service.COLOUR_TAXA[2],
    ]
    uploaded = read_config(classifier_config) | {"classes": gapped}

    response = client.post("/api/v1/session", json={"classifier": uploaded})

    assert response.status_code == 422
    assert "class index 1 has a gap" in response.json()["detail"]
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_unknown_role_is_rejected(client, service_configs) -> None:
    """A misspelled role is a 422, not a silent rebuild from env."""
    detector_config, _ = service_configs
    old = client.get("/api/v1/session").json()

    response = client.post(
        "/api/v1/session", json={"detectr": read_config(detector_config)}
    )

    assert response.status_code == 422
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_unset_env_for_an_omitted_role_is_rejected(
    client, service_configs
) -> None:
    """A role without an uploaded config needs its env setting; otherwise 422 naming it."""
    detector_config, _ = service_configs
    old = client.get("/api/v1/session").json()
    client.app.state.settings.CLASSIFIER_CONFIG = None

    response = client.post(
        "/api/v1/session",
        json={"detector": read_config(detector_config)},
    )

    assert response.status_code == 422
    assert "CLASSIFIER_CONFIG" in response.json()["detail"]
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_failing_hub_download_is_rejected(
    client, offline_hub
) -> None:
    """A bundle that cannot be downloaded gives 502; the running session stays."""
    old = client.get("/api/v1/session").json()
    uploaded = _hub_classifier_values()

    response = client.post("/api/v1/session", json={"classifier": uploaded})

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert uploaded["hf_repo"] in detail
    assert uploaded["hf_revision"] in detail
    assert client.get("/api/v1/session").json() == old


def test_post_session_with_failing_speciesnet_download_is_rejected(
    client, monkeypatch
) -> None:
    """A download failing inside the SpeciesNet SDK gives 502; the running session stays."""
    old = client.get("/api/v1/session").json()

    def failing_sdk(model_name, **kwargs):
        raise requests.ConnectionError("network unreachable")

    monkeypatch.setattr(
        "ml_pipeline.backends.speciesnet.SpeciesNetDetector", failing_sdk
    )
    model_path = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
    uploaded = {
        "type": "SpeciesnetDetector",
        "info": TinyService.DETECTOR_INFO,
        "preprocessing": {},
        "conf_limit": 0.1,
        "model_path": model_path,
    }

    response = client.post("/api/v1/session", json={"detector": uploaded})

    assert response.status_code == 502
    assert model_path in response.json()["detail"]
    assert client.get("/api/v1/session").json() == old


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


def test_config_file_that_is_not_utf8_is_unavailable_or_rejected(
    client, service_configs, tmp_path
):
    """A config file in another encoding (here Latin-1 with an umlaut) cannot be read: the lazy
    build answers 503, and POST without a body (re-reading env) answers 422."""
    detector_config, _ = service_configs
    latin1_config = tmp_path / "detector_latin1.yaml"
    latin1_config.write_bytes(
        detector_config.read_text()
        .replace("TinyDetector", "TínyDetector")
        .encode("latin-1")
    )
    client.app.state.settings.DETECTOR_CONFIG = latin1_config

    lazy = client.get("/api/v1/session")
    rebuilt = client.post("/api/v1/session")

    assert lazy.status_code == 503
    assert "UnicodeDecodeError" in lazy.json()["detail"]
    assert rebuilt.status_code == 422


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
    values = _hub_classifier_values()
    classifier_config.write_text(yaml.safe_dump(values), encoding="utf-8")
    _install_pinned_bundle(offline_hub, classifier_bundle)

    response = _fresh_client(detector_config, classifier_config).get("/api/v1/session")

    assert response.status_code == 200
    classifier_card = response.json()["models"][1]
    assert classifier_card["source"] == str(classifier_config)
    assert classifier_card["weights"] == (
        f"hf:org/rodent-models/export.onnx@{values['hf_revision']}"
    )


def test_post_session_with_hub_config_loads_the_pinned_bundle(
    onnx_env_configs, classifier_bundle, offline_hub
) -> None:
    """The deployed model card names the graph in its pinned Hub bundle."""
    uploaded = _hub_classifier_values()
    _install_pinned_bundle(offline_hub, classifier_bundle)
    client = _fresh_client(*onnx_env_configs)

    response = client.post("/api/v1/session", json={"classifier": uploaded})

    assert response.status_code == 200
    classifier_card = response.json()["models"][1]
    assert classifier_card["source"] == "request"
    assert classifier_card["weights"] == (
        f"hf:org/rodent-models/export.onnx@{uploaded['hf_revision']}"
    )


def test_invalid_onnx_reload_keeps_the_running_session(
    onnx_env_configs, classifier_bundle, onnx_bundles
) -> None:
    """A graph/manifest mismatch is a 422 and the live session still serves its original cards."""
    client = _fresh_client(*onnx_env_configs)
    before = client.get("/api/v1/session")
    assert before.status_code == 200
    detector, classifier = (read_config(path) for path in onnx_env_configs)

    onnx_bundles.edit_manifest(classifier_bundle, opsets={"ai.onnx": 17})
    failure = client.post(
        "/api/v1/session", json={"detector": detector, "classifier": classifier}
    )

    assert failure.status_code == 422
    assert "opset" in failure.json()["detail"].lower()
    after = client.get("/api/v1/session")
    assert after.status_code == 200
    assert after.json() == before.json()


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
