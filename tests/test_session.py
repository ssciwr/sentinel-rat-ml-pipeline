"""Tests for the session (`ml_pipeline.session.session`), run with the tiny service models."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ml_pipeline.core.types import ModelInfo
from ml_pipeline.models.model import OnnxClassifier, OnnxDetector
from ml_pipeline.session.schemas import ClassifierCard, DetectorCard, SessionInfo
from ml_pipeline.session.session import (
    ConfigSource,
    Session,
    SessionConfigError,
    build_session,
)
from tests.service_support import (
    CLASSIFIER_INFO,
    COLOUR_TAXA,
    DETECTOR_INFO,
    DETECTOR_LABELS,
    config_values,
)


def test_config_source_from_file_keeps_values_and_path(service_configs):
    """A config read from a file keeps its parsed mapping and names the file as its source."""
    detector_config, _ = service_configs
    config = ConfigSource.from_file(detector_config)
    assert config.values == config_values(detector_config)
    assert config.source == str(detector_config)


def test_config_source_from_request_keeps_values(service_configs):
    """An uploaded config keeps its mapping; its source is the request."""
    detector_config, _ = service_configs
    values = config_values(detector_config)
    config = ConfigSource.from_request(values)
    assert config.values == values
    assert config.source == "request"


def test_config_source_from_missing_file_raises(tmp_path):
    """A missing config file is a FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        ConfigSource.from_file(tmp_path / "missing.yaml")


def test_session_holds_models_and_configs(service_session, service_configs):
    """A built session holds both models, the configs they were built from and its UTC
    creation time."""
    detector_config, classifier_config = service_configs
    assert type(service_session.detector) is OnnxDetector
    assert type(service_session.classifier) is OnnxClassifier
    assert service_session.detector_config.source == str(detector_config)
    assert service_session.classifier_config.source == str(classifier_config)
    assert isinstance(service_session.created_at, datetime)
    assert service_session.created_at.utcoffset() == UTC.utcoffset(None)


@pytest.mark.parametrize(
    ("detector_role", "classifier_role"),
    [
        ("detector", "detector"),
        ("classifier", "classifier"),
        ("classifier", "detector"),
    ],
    ids=["detector_as_classifier", "classifier_as_detector", "swapped"],
)
def test_session_rejects_a_model_of_the_wrong_kind(
    service_configs, detector_role, classifier_role
):
    """Each role must get a model of its kind: a detector config as classifier, a classifier
    config as detector, or both swapped are TypeErrors."""
    paths = dict(zip(["detector", "classifier"], service_configs))
    with pytest.raises(TypeError):
        Session.build(
            ConfigSource.from_file(paths[detector_role]),
            ConfigSource.from_file(paths[classifier_role]),
        )


def test_wrong_kind_is_rejected_before_any_model_is_loaded(service_configs, tmp_path):
    """A config of the wrong kind fails on its `type`, before the other config's (here missing)
    weights would be loaded."""
    detector_config, _ = service_configs
    classifier_values = config_values(detector_config)
    detector_values = classifier_values | {"bundle_path": str(tmp_path / "missing")}
    with pytest.raises(TypeError):
        Session.build(
            ConfigSource.from_request(detector_values),
            ConfigSource.from_request(classifier_values),
        )


@pytest.mark.parametrize(
    "detector_values",
    [
        {
            "type": "OnnxDetector",
            "bundle_path": "/nonexistent/detector_bundle",
            "conf_limit": 0.5,
        },
        {
            "type": "YoloDetector",
            "info": DETECTOR_INFO,
            "model_path": "/nonexistent/detector.pt",
            "preprocessing": {},
            "conf_limit": 0.5,
        },
    ],
    ids=["onnx", "yolo"],
)
def test_both_configs_are_validated_before_any_model_is_loaded(
    service_configs, detector_values
):
    """With a detector whose weights are missing and a classifier with an invalid
    `conf_limit`, the error is the classifier's config error, not the missing file."""
    _, classifier_config = service_configs
    classifier_values = config_values(classifier_config) | {"conf_limit": 2.0}

    with pytest.raises(SessionConfigError, match="conf_limit") as error:
        build_session(
            ConfigSource.from_request(detector_values),
            ConfigSource.from_request(classifier_values),
        )

    assert "FileNotFoundError" not in str(error.value)


def test_session_info_has_one_card_per_model(service_session, service_configs):
    """The model cards describe the running detector and classifier, detector first."""
    detector_config, classifier_config = service_configs

    info = service_session.info()

    assert isinstance(info, SessionInfo)
    assert info.created_at == service_session.created_at
    detector_card, classifier_card = info.models
    assert detector_card == DetectorCard(
        role="detector",
        type="OnnxDetector",
        info=ModelInfo(**DETECTOR_INFO),
        source=str(detector_config),
        conf_limit=0.5,
        weights=str(Path(config_values(detector_config)["bundle_path"]) / "model.onnx"),
        card=(
            Path(config_values(detector_config)["bundle_path"]) / "README.md"
        ).read_text(),
        labels=DETECTOR_LABELS,
    )
    assert classifier_card == ClassifierCard(
        role="classifier",
        type="OnnxClassifier",
        info=ModelInfo(**CLASSIFIER_INFO),
        source=str(classifier_config),
        conf_limit=0.05,
        weights=str(
            Path(config_values(classifier_config)["bundle_path"]) / "model.onnx"
        ),
        card=(
            Path(config_values(classifier_config)["bundle_path"]) / "README.md"
        ).read_text(),
        num_classes=len(COLOUR_TAXA),
    )


def test_detector_card_shows_labels_after_label_map(service_configs):
    """The card lists the labels the detector returns, i.e. with label_map applied."""
    detector_config, classifier_config = service_configs
    values = config_values(detector_config) | {"label_map": {"human": "person"}}

    session = Session.build(
        ConfigSource.from_request(values), ConfigSource.from_file(classifier_config)
    )

    detector_card = session.info().models[0]
    assert detector_card.labels == ["animal", "person"]
    assert detector_card.source == "request"


def test_detector_card_lists_merged_labels_once(service_configs):
    """If label_map merges labels, each returned label is listed once."""
    detector_config, classifier_config = service_configs
    values = config_values(detector_config) | {"label_map": {"human": "animal"}}

    session = Session.build(
        ConfigSource.from_request(values), ConfigSource.from_file(classifier_config)
    )

    assert session.info().models[0].labels == ["animal"]


def _renaming_detector_values(detector_config, new_name: str) -> dict:
    """The detector config with its `animal` label renamed to `new_name`."""
    return config_values(detector_config) | {"label_map": {"animal": new_name}}


@settings(
    deadline=None,
    max_examples=15,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(new_name=st.text(min_size=1).filter(lambda name: name != "animal"))
def test_detector_that_renames_animal_is_rejected(service_configs, new_name):
    """Only `animal` detections are classified, so a detector whose output labels lack
    `animal` is a SessionConfigError naming it, whatever the new label is."""
    detector_config, classifier_config = service_configs

    with pytest.raises(SessionConfigError, match="animal"):
        build_session(
            ConfigSource.from_request(
                _renaming_detector_values(detector_config, new_name)
            ),
            ConfigSource.from_file(classifier_config),
        )


def test_animal_check_runs_before_the_classifier_is_loaded(service_configs):
    """With a detector that renames `animal` and a classifier whose weights are missing, the
    error is the `animal` one, not the missing file."""
    detector_config, classifier_config = service_configs
    classifier_values = config_values(classifier_config) | {
        "bundle_path": "/nonexistent/classifier_bundle"
    }

    with pytest.raises(SessionConfigError, match="animal") as error:
        build_session(
            ConfigSource.from_request(
                _renaming_detector_values(detector_config, "critter")
            ),
            ConfigSource.from_request(classifier_values),
        )

    assert "FileNotFoundError" not in str(error.value)
