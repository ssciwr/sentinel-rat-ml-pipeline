"""The built image, driven over HTTP. Run with `RUN_E2E=1`; needs Docker."""

import os
from pathlib import Path

import pytest
import yaml
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT

from tests.e2e.service_container import ServiceContainer
from tests.support.onnx_bundles import OnnxBundles
from tests.support.taxonomy import TaxonomyKit

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.environ.get("RUN_E2E") != "1",
        reason="Set RUN_E2E=1 to run the end-to-end tests (needs Docker)",
    ),
]


@pytest.fixture(scope="module")
def yolo_configs() -> dict[str, dict]:
    """Session request body running the stock YOLO weights: every COCO class counts as `animal`,
    and the ImageNet outputs get an invented taxonomy."""
    coco = yaml.safe_load(
        (ULTRALYTICS_ROOT / "cfg/datasets/coco.yaml").read_text(encoding="utf-8")
    )
    return {
        "detector": {
            "type": "YoloDetector",
            "info": {"name": "e2e-yolo-detector"},
            "model_path": "yolo26n.pt",
            "conf_limit": 0.01,
            "preprocessing": {},
            "label_map": {name: "animal" for name in coco["names"].values()},
        },
        "classifier": {
            "type": "YoloClassifier",
            "info": {"name": "e2e-yolo-classifier"},
            "model_path": "yolo26n-cls.pt",
            # 1 / number of classes: at least the most likely class always reaches it
            "conf_limit": 0.001,
            "preprocessing": {},
            "classes": TaxonomyKit.placeholder_taxa(1000),
        },
    }


def _hub_config(role: str) -> dict:
    """Deployment config of the test model on Hugging Face for a role, from `configs/`."""
    path = Path(__file__).parent / "configs" / f"onnx_{role}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _analyze(service: ServiceContainer, *image_paths: str) -> list[dict]:
    """The results of analysing images of the watch folder."""
    body = service.request_json(
        "POST", "/api/v1/analyze", json={"image_paths": list(image_paths)}
    )
    return body["results"]


def _cards(session: dict) -> tuple[dict, dict]:
    """The detector and classifier card of a session response."""
    detector, classifier = session["models"]
    assert (detector["role"], classifier["role"]) == ("detector", "classifier")
    return detector, classifier


def _assert_relative_box(box: dict) -> None:
    """A box lies inside the image and its corners are ordered."""
    assert 0 <= box["x_min"] <= box["x_max"] <= 1
    assert 0 <= box["y_min"] <= box["y_max"] <= 1


def _assert_hub_weights(card: dict, deployment: dict) -> None:
    """The weights of a model card come from the repo and commit of its deployment."""
    assert card["weights"].startswith(f"hf:{deployment['hf_repo']}/")
    assert card["weights"].endswith(f"@{deployment['hf_revision']}")


def test_health_answers_before_any_model_is_loaded(
    fresh_service: ServiceContainer,
) -> None:
    assert fresh_service.request_json("GET", "/health") == {"status": "ok"}


def test_first_session_request_builds_the_baseline_session(
    fresh_service: ServiceContainer,
) -> None:
    detector, classifier = _cards(fresh_service.request_json("GET", "/api/v1/session"))

    assert detector["type"] == "SpeciesnetDetector"
    assert detector["info"]["name"] == "speciesnet-detector"
    assert detector["source"] == ServiceContainer.DETECTOR_CONFIG
    assert classifier["type"] == "SpeciesnetClassifier"
    assert classifier["info"]["name"] == "speciesnet-classifier"
    assert classifier["source"] == ServiceContainer.CLASSIFIER_CONFIG


def test_baseline_analysis_finds_and_classifies_an_animal(
    service: ServiceContainer,
) -> None:
    service.request_json("POST", "/api/v1/session")

    results = _analyze(service, "rodent.jpg")

    (result,) = results
    assert result["image_path"] == "rodent.jpg"
    assert result["detection_model"]["name"] == "speciesnet-detector"
    assert result["classification_model"]["name"] == "speciesnet-classifier"
    animals = [d for d in result["detections"] if d["detected_class"] == "animal"]
    assert animals
    assert any(d["classifications"] for d in animals)
    for detection in result["detections"]:
        _assert_relative_box(detection["bbox"])


def test_missing_image_is_left_out_of_the_results(
    service: ServiceContainer,
) -> None:
    service.request_json("POST", "/api/v1/session")

    results = _analyze(service, "rodent.jpg", "missing.jpg", "rodent.jpg")

    assert [result["image_path"] for result in results] == ["rodent.jpg"] * 2


def test_posted_yolo_configs_build_a_session(
    service: ServiceContainer, yolo_configs: dict[str, dict]
) -> None:
    detector, classifier = _cards(
        service.request_json("POST", "/api/v1/session", json=yolo_configs)
    )

    assert detector["type"] == "YoloDetector"
    assert detector["weights"] == "yolo26n.pt"
    assert detector["source"] == "request"
    assert detector["labels"] == ["animal"]
    assert classifier["type"] == "YoloClassifier"
    assert classifier["weights"] == "yolo26n-cls.pt"
    assert classifier["source"] == "request"
    assert classifier["num_classes"] == 1000


def test_yolo_analysis_classifies_animals_with_the_posted_taxonomy(
    service: ServiceContainer, yolo_configs: dict[str, dict]
) -> None:
    service.request_json("POST", "/api/v1/session", json=yolo_configs)

    results = _analyze(service, "rodent.jpg")

    (result,) = results
    assert result["detection_model"]["name"] == "e2e-yolo-detector"
    assert result["classification_model"]["name"] == "e2e-yolo-classifier"
    assert result["detections"]
    taxa = {
        (taxon["genus"], taxon["species"])
        for taxon in yolo_configs["classifier"]["classes"]
    }
    for detection in result["detections"]:
        assert detection["detected_class"] == "animal"
        _assert_relative_box(detection["bbox"])
        assert detection["classifications"]
        for classification in detection["classifications"]:
            assert (classification["genus"], classification["species"]) in taxa


def test_posting_only_a_classifier_takes_the_detector_from_the_environment(
    service: ServiceContainer, yolo_configs: dict[str, dict]
) -> None:
    # a posted detector runs first, so keeping it can be told from rebuilding from the env
    service.request_json("POST", "/api/v1/session", json=yolo_configs)

    # renamed, so a replaced classifier can be told from the running one
    replacement = yolo_configs["classifier"] | {
        "info": {"name": "e2e-replacement-classifier"}
    }

    detector, classifier = _cards(
        service.request_json(
            "POST", "/api/v1/session", json={"classifier": replacement}
        )
    )

    assert detector["type"] == "SpeciesnetDetector"
    assert detector["source"] == ServiceContainer.DETECTOR_CONFIG
    assert classifier["type"] == "YoloClassifier"
    assert classifier["info"]["name"] == "e2e-replacement-classifier"
    assert classifier["source"] == "request"


def test_copied_onnx_bundles_return_their_boxes_and_classes(
    service: ServiceContainer, install_bundles
) -> None:
    bodies = install_bundles(service)
    service.request_json("POST", "/api/v1/session", json=bodies["valid"])

    (result,) = _analyze(service, "rodent.jpg")

    assert result["detection_model"]["name"] == "e2e-detector"
    assert result["classification_model"]["name"] == "e2e-classifier"
    unknown_ranks = dict.fromkeys(
        ("kingdom", "phylum", "class_name", "order", "family", "common_name")
    )
    assert result["detections"] == [
        {
            "detected_class": "animal",
            "confidence": 0.875,
            "bbox": {
                "x_min": 0.125,
                "y_min": 0.25,
                "x_max": 0.5,
                "y_max": 0.75,
            },
            "classifications": [
                unknown_ranks
                | {
                    "genus": "Genusgreen",
                    "species": "green",
                    "confidence": 0.75,
                }
            ],
        },
        {
            "detected_class": "human",
            "confidence": 0.75,
            "bbox": {
                "x_min": 0.5,
                "y_min": 0.125,
                "x_max": 0.875,
                "y_max": 0.5,
            },
            "classifications": [],
        },
    ]


def test_broken_bundle_is_rejected_and_the_running_session_stays(
    service: ServiceContainer, install_bundles
) -> None:
    bodies = install_bundles(service)
    running = service.request_json("POST", "/api/v1/session", json=bodies["valid"])

    response = service.request("POST", "/api/v1/session", json=bodies["broken"])

    assert response.status_code == 422, f"{response.text}\n{service.logs()}"
    # rejected for the planted fault, not e.g. for a bundle that was not copied
    assert "opsets" in response.json()["detail"]
    assert service.request_json("GET", "/api/v1/session") == running


def test_copied_bundles_build_a_session_again_after_a_restart(
    fresh_service: ServiceContainer, install_bundles
) -> None:
    body = install_bundles(fresh_service)["valid"]
    before = fresh_service.request_json("POST", "/api/v1/session", json=body)

    fresh_service.restart()
    after = fresh_service.request_json("POST", "/api/v1/session", json=body)

    assert after["models"] == before["models"]
    detector, classifier = _cards(after)
    assert detector["info"]["name"] == "e2e-detector"
    assert classifier["info"]["name"] == "e2e-classifier"


def test_hub_classifier_recognises_the_rodent_behind_a_full_frame_detector(
    service: ServiceContainer, onnx_bundles: OnnxBundles, tmp_path: Path
) -> None:
    hub_classifier = _hub_config("classifier")
    # one `animal` box covering the whole image, so the classifier sees the image itself
    detector = onnx_bundles.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info={"name": "e2e-full-frame-detector", "version": "1"},
        classes=["animal"],
        output=[[[0, 0, 1, 1, 0.875, 0]]],
    )
    target = "/models/e2e-full-frame-detector"
    service.replace_folder(detector, target)
    body = {
        "detector": onnx_bundles.deployment(Path(target), "detector"),
        "classifier": hub_classifier,
    }

    _, classifier = _cards(service.request_json("POST", "/api/v1/session", json=body))

    assert classifier["type"] == "OnnxClassifier"
    assert classifier["num_classes"] == 20
    _assert_hub_weights(classifier, hub_classifier)

    (result,) = _analyze(service, "rodent.jpg")

    (detection,) = result["detections"]
    assert detection["detected_class"] == "animal"
    assert detection["bbox"] == {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}
    top = max(detection["classifications"], key=lambda c: c["confidence"])
    assert (top["genus"], top["species"]) == ("Mus", "musculus")
    assert top["confidence"] == pytest.approx(0.7755, abs=0.01)


def test_hub_detector_label_map_adherence(
    service: ServiceContainer,
) -> None:
    body = {role: _hub_config(role) for role in ("detector", "classifier")}

    detector, _ = _cards(service.request_json("POST", "/api/v1/session", json=body))

    assert detector["type"] == "OnnxDetector"
    assert sorted(detector["labels"]) == ["animal", "monster"]
    _assert_hub_weights(detector, body["detector"])

    # owl.jpg is a CC0 photo of Ketupa zeylonensis, a `monster` in the label map:
    # https://www.inaturalist.org/observations/399059512
    rodent, owl = _analyze(service, "rodent.jpg", "owl.jpg")

    assert any(d["detected_class"] == "animal" for d in rodent["detections"])
    assert any(d["detected_class"] == "monster" for d in owl["detections"])
    for detection in rodent["detections"] + owl["detections"]:
        box = detection["bbox"]
        _assert_relative_box(box)
        # boxes left in input pixels and only clamped to 0-1 would collapse to zero area
        assert box["x_min"] < box["x_max"]
        assert box["y_min"] < box["y_max"]
        # only `animal` detections are passed on to the classifier
        if detection["detected_class"] == "animal":
            assert detection["classifications"]
        elif detection["detected_class"] == "monster":
            assert detection["classifications"] == []
        else:
            pytest.fail(f"label outside the label map: {detection['detected_class']}")
