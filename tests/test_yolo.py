"""Tests of the YOLO backend (`ml_pipeline.backends.yolo`).

Inference runs the pretrained default models, downloaded once into the pytest cache. Preprocessing
given in a config is tested here too, as the YOLO models are the ones that take it.
"""

import socket
from pathlib import Path

import pytest
from PIL import Image, ImageOps
from pydantic import ValidationError
from torchvision.transforms import v2

from ml_pipeline.backends.yolo import YoloClassifier, YoloDetector
from ml_pipeline.registry import ModelRegistry


@pytest.fixture
def yolo_config(model_kit):
    """A builder of YOLO configs."""

    def yolo_config(role: str, **overrides) -> dict:
        """A YOLO config without a weights source, with optional additions and overrides."""
        return {
            "type": f"Yolo{role.capitalize()}",
            "info": model_kit.INFO,
            "preprocessing": {},
            "conf_limit": 0.25,
        } | overrides

    return yolo_config


@pytest.fixture
def sourceless_config(yolo_config, taxonomy):
    """A builder of the configs the validation tests complete."""

    def sourceless_config(model_type: str) -> dict:
        """A config of one YOLO model that is valid once it names a weights source."""
        match model_type:
            case "YoloDetector":
                return yolo_config("detector")
            case "YoloClassifier":
                return yolo_config("classifier", classes=taxonomy.placeholder_taxa(2))
            case _:
                raise ValueError(f"no YOLO config for {model_type!r}")

    return sourceless_config


# ----------------------------------------------------------- preprocessing in a config


@pytest.mark.parametrize("model_type", ["YoloDetector", "YoloClassifier"])
@pytest.mark.parametrize(
    "name", ["no_such_transform", "functional", "query_size", "transform"]
)
def test_unknown_transform_name_fails_when_the_config_is_parsed(
    hub_stub, model_type, name, model_kit, sourceless_config
):
    """A misspelled transform is reported by name before any weights are downloaded."""
    config = sourceless_config(model_type) | {
        "preprocessing": {name: {}},
        "hf_repo": "org/repo",
        "hf_filename": "model.pt",
    }
    with pytest.raises(ValidationError, match=name):
        model_kit.parse(config)
    assert hub_stub == []


@pytest.mark.parametrize(
    "preprocessing",
    [
        ["resize"],
        "resize",
        3,
        {"resize": 16},
        {"resize": [16, 16]},
        {"resize": "bilinear"},
        {1: {}},
        {None: {}},
        {("resize",): {}},
    ],
)
def test_malformed_preprocessing_fails_when_the_config_is_parsed(
    preprocessing, model_kit, error_fields, sourceless_config
):
    """Preprocessing maps transform names (strings) to kwargs mappings."""
    config = sourceless_config("YoloDetector") | {
        "model_path": "model.pt",
        "preprocessing": preprocessing,
    }
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert "preprocessing" in error_fields(raised.value)


@pytest.mark.parametrize("preprocessing", [{}, None, {"resize": {"size": [8, 8]}}])
def test_yolo_config_accepts_empty_and_known_preprocessing(
    preprocessing, model_kit, sourceless_config
):
    """An empty node, YAML null and known transforms are valid."""
    model_kit.parse(
        sourceless_config("YoloDetector")
        | {"model_path": "model.pt", "preprocessing": preprocessing}
    )


@pytest.mark.parametrize("model_type", ["YoloDetector", "YoloClassifier"])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"no_such_argument": 1}, {"size": [8, 8], "interpolation": "cubicish"}],
    ids=["missing_argument", "unknown_argument", "unknown_interpolation"],
)
def test_bad_transform_arguments_fail_before_any_hub_download(
    hub_stub, model_type, kwargs, sourceless_config
):
    """Arguments are checked by the transform itself: the config parses, building the model
    raises a ValueError before its weights are downloaded."""
    config = sourceless_config(model_type) | {
        "preprocessing": {"resize": kwargs},
        "hf_repo": "org/repo",
        "hf_filename": "model.pt",
    }
    model_class = ModelRegistry.lookup(config).load()
    parsed = model_class.Config.model_validate(config)
    with pytest.raises(ValueError, match="(?i)resize"):
        model_class.from_config(parsed)
    assert hub_stub == []


# --------------------------------------------------------------------- weights sources


@pytest.mark.parametrize("model_type", ["YoloDetector", "YoloClassifier"])
@pytest.mark.parametrize(
    "source",
    [
        {"model_path": "model.pt"},
        {"hf_repo": "org/repo", "hf_filename": "model.pt"},
        {"hf_repo": "org/repo", "hf_filename": "model.pt", "hf_revision": "v1"},
    ],
    ids=["local", "hub", "hub_revision"],
)
def test_yolo_config_accepts_one_weights_source(
    hub_stub, model_type, source, model_kit, sourceless_config
):
    """A local path or a Hub file (optionally at a revision); parsing downloads nothing."""
    model_kit.parse(sourceless_config(model_type) | source)
    assert hub_stub == []


@pytest.mark.parametrize("model_type", ["YoloDetector", "YoloClassifier"])
@pytest.mark.parametrize(
    "source",
    [
        {},
        {"model_path": "model.pt", "hf_repo": "org/repo", "hf_filename": "model.pt"},
        {"hf_repo": "org/repo"},
        {"model_path": "model.pt", "hf_filename": "other.pt"},
        {"model_path": "model.pt", "hf_revision": "v1"},
        {"hf_filename": "model.pt"},
    ],
    ids=[
        "neither_source",
        "two_sources",
        "repo_without_filename",
        "filename_without_repo",
        "revision_without_repo",
        "only_filename",
    ],
)
def test_yolo_config_rejects_invalid_weights_sources(
    hub_stub, model_type, source, model_kit, sourceless_config
):
    """Conflicting and incomplete weights sources fail without contacting the Hub."""
    with pytest.raises(ValidationError, match="model_path|hf_"):
        model_kit.parse(sourceless_config(model_type) | source)
    assert hub_stub == []


# --------------------------------------------------------------------------- inference


def _direct_yolo_detections(
    weights: Path, image: Image.Image, conf: float
) -> list[tuple[float, str]]:
    """(score, COCO name) of every box of a plain ultralytics call, sorted by descending score."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    result = model.predict(source=image, conf=conf, device="cpu", verbose=False)[0]
    boxes = result.boxes
    pairs = [
        (score, model.names[int(cls)])
        for score, cls in zip(boxes.conf.tolist(), boxes.cls.tolist())
    ]
    return sorted(pairs, key=lambda pair: pair[0], reverse=True)


def test_yolo_detector_returns_labelled_boxes_of_all_classes(
    yolo_weights, ultralytics_images, model_kit, payload_checks, open_rgb, yolo_config
):
    """The pretrained COCO detector: every box of every class is kept and labelled with its
    COCO name, with the same scores as a plain ultralytics call, sorted above conf_limit."""
    weights = yolo_weights("yolo26n.pt")
    model = model_kit.build(
        yolo_config("detector", model_path=weights, conf_limit=0.25)
    )
    image = open_rgb(ultralytics_images["bus"])
    detections = model.predict(image)

    expected = _direct_yolo_detections(weights, image, conf=0.25)
    assert [d.confidence for d in detections] == pytest.approx(
        [score for score, _ in expected], abs=1e-4
    )
    # compared as sorted (score, label) pairs, so exactly tied scores cannot flip the order
    returned = sorted((round(d.confidence, 4), d.detected_class) for d in detections)
    assert returned == sorted((round(score, 4), name) for score, name in expected)
    assert {"person", "bus"} <= {d.detected_class for d in detections}
    payload_checks.detector_payload(detections, conf_limit=0.25)


def test_yolo_label_map_renames_coco_labels(
    yolo_weights, ultralytics_images, model_kit, open_rgb, yolo_config
):
    """label_map renames COCO names: `bus` becomes `vehicle`, other labels stay."""
    model = model_kit.build(
        yolo_config(
            "detector",
            model_path=yolo_weights("yolo26n.pt"),
            conf_limit=0.25,
            label_map={"bus": "vehicle"},
        )
    )
    detections = model.predict(open_rgb(ultralytics_images["bus"]))
    labels = {d.detected_class for d in detections}
    assert "vehicle" in labels
    assert "bus" not in labels
    assert "person" in labels


def test_yolo_label_map_with_unknown_label_raises(yolo_weights, model_kit, yolo_config):
    """A label_map key that is no COCO name of the loaded model is rejected after loading."""
    with pytest.raises(ValueError, match="buss"):
        model_kit.build(
            yolo_config(
                "detector",
                model_path=yolo_weights("yolo26n.pt"),
                conf_limit=0.25,
                label_map={"buss": "vehicle"},
            )
        )


def test_yolo_applies_configured_preprocessing(
    yolo_weights, ultralytics_images, model_kit, open_rgb, yolo_config
):
    """Configured transforms run before YOLO: a horizontal flip config gives the same
    detections as running ultralytics on the mirrored image."""
    weights = yolo_weights("yolo26n.pt")
    model = model_kit.build(
        yolo_config(
            "detector",
            model_path=weights,
            preprocessing={"random_horizontal_flip": {"p": 1.0}},
            conf_limit=0.25,
        )
    )
    image = open_rgb(ultralytics_images["bus"])
    detections = model.predict(image)
    expected = _direct_yolo_detections(weights, ImageOps.mirror(image), conf=0.25)
    assert [d.confidence for d in detections] == pytest.approx(
        [score for score, _ in expected], abs=1e-4
    )


def test_yolo_missing_non_asset_path_raises_without_network(
    tmp_path, monkeypatch, model_kit, yolo_config
):
    """A missing file that is not an ultralytics asset name fails immediately and offline."""
    attempts = []

    def record_connect(self, address):
        attempts.append(address)
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", record_connect)
    with pytest.raises(FileNotFoundError):
        model_kit.build(
            yolo_config(
                "detector",
                model_path=tmp_path / "rodnet.pt",
                conf_limit=0.25,
            )
        )
    assert attempts == []


def test_yolo_preprocessing_accepts_an_interpolation_string(
    yolo_weights, ultralytics_images, model_kit, open_rgb, yolo_config
):
    """`interpolation: bilinear` in a YAML config selects torchvision's interpolation mode."""
    weights = yolo_weights("yolo26n.pt")
    model = model_kit.build(
        yolo_config(
            "detector",
            model_path=weights,
            preprocessing={"resize": {"size": [320, 320], "interpolation": "bilinear"}},
            conf_limit=0.25,
        )
    )
    image = open_rgb(ultralytics_images["bus"])
    detections = model.predict(image)
    resize = v2.Resize([320, 320], interpolation=v2.InterpolationMode.BILINEAR)
    expected = _direct_yolo_detections(weights, resize(image), conf=0.25)
    assert [d.confidence for d in detections] == pytest.approx(
        [score for score, _ in expected], abs=1e-4
    )


def test_yolo_rejects_non_pil_preprocessing_output(
    yolo_weights, ultralytics_images, model_kit, open_rgb, yolo_config
):
    """YOLO preprocesses internally, so configured transforms must keep PIL images."""
    model = model_kit.build(
        yolo_config(
            "detector",
            model_path=yolo_weights("yolo26n.pt"),
            preprocessing={"pil_to_tensor": {}},
            conf_limit=0.25,
        )
    )
    with pytest.raises(TypeError):
        model.predict(open_rgb(ultralytics_images["bus"]))


def test_yolo_classifier_maps_probabilities_to_taxonomy(
    yolo_weights,
    ultralytics_images,
    model_kit,
    payload_checks,
    open_rgb,
    taxonomy,
    yolo_config,
):
    """The pretrained ImageNet classifier: every class at conf_limit 0, sorted,
    conf_limit-filtered classifications carrying the configured taxonomy."""
    taxa = taxonomy.placeholder_taxa(1000)  # one entry per ImageNet class
    model, unlimited = [
        model_kit.build(
            yolo_config(
                "classifier",
                model_path=yolo_weights("yolo26n-cls.pt"),
                conf_limit=conf_limit,
                classes=taxa,
            )
        )
        for conf_limit in (0.05, 0.0)
    ]
    image = open_rgb(ultralytics_images["bus"])

    payload_checks.classifier_payload(
        model.predict(image),
        unlimited.predict(image),
        taxa,
        conf_limit=0.05,
        sum_atol=1e-4,
    )


def test_config_files_build_yolo_models(yolo_weights, tmp_path, model_kit, taxonomy):
    """`type: YoloDetector` / `type: YoloClassifier` build the YOLO models."""
    detector_config = {
        "type": "YoloDetector",
        "info": model_kit.INFO,
        "model_path": str(yolo_weights("yolo26n.pt")),
        "preprocessing": {},
        "conf_limit": 0.25,
    }
    classifier_config = {
        "type": "YoloClassifier",
        "info": model_kit.INFO,
        "model_path": str(yolo_weights("yolo26n-cls.pt")),
        "preprocessing": {},
        "conf_limit": 0.05,
        "classes": taxonomy.placeholder_taxa(1000),
    }
    assert (
        type(
            model_kit.build_from_file(
                model_kit.write_config(tmp_path / "det.yaml", detector_config)
            )
        )
        is YoloDetector
    )
    assert (
        type(
            model_kit.build_from_file(
                model_kit.write_config(tmp_path / "cls.yaml", classifier_config)
            )
        )
        is YoloClassifier
    )


def test_yolo_weights_of_the_wrong_task_raise(
    yolo_weights, model_kit, taxonomy, yolo_config
):
    """Classifier weights for a detector (and vice versa) are rejected at construction."""
    with pytest.raises(ValueError, match="classify") as wrong_task:
        model_kit.build(
            yolo_config(
                "detector",
                model_path=yolo_weights("yolo26n-cls.pt"),
                conf_limit=0.25,
            )
        )
    assert "YoloDetector needs 'detect'" in str(wrong_task.value)
    with pytest.raises(ValueError, match="detect") as wrong_task:
        model_kit.build(
            yolo_config(
                "classifier",
                model_path=yolo_weights("yolo26n.pt"),
                conf_limit=0.05,
                classes=taxonomy.placeholder_taxa(80),
            )
        )
    assert "YoloClassifier needs 'classify'" in str(wrong_task.value)


def test_yolo_classifier_taxonomy_gap_fails_before_loading_weights(
    tmp_path, model_kit, yolo_config
):
    """A gap in the configured taxonomy is a config error: it is reported when the config is
    parsed, before any weights are loaded (here the weights file does not exist)."""
    gap = {"class_name": "Mammalia", "order": "Rodentia", "genus": "Rattus"}
    with pytest.raises(ValidationError, match="class index 1 has a gap: family"):
        model_kit.build(
            yolo_config(
                "classifier",
                model_path=tmp_path / "missing.pt",
                classes=[{"common_name": "blank"}, gap],
            )
        )


def test_yolo_classifier_taxonomy_count_mismatch_raises(
    yolo_weights, model_kit, taxonomy, yolo_config
):
    """The number of taxonomy entries must equal the model's number of classes."""
    with pytest.raises(ValueError):
        model_kit.build(
            yolo_config(
                "classifier",
                model_path=yolo_weights("yolo26n-cls.pt"),
                conf_limit=0.05,
                classes=taxonomy.placeholder_taxa(999),
            )
        )
