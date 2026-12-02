"""Tests for the detection, classification and analysis services, run with tiny real models.

The `service_session` fixture (tests/conftest.py) runs the tiny-model configs of
tests/service_support.py: a detector with a fixed `animal` box (left half) and `human` box
(right half), and a classifier that classifies by dominant colour.
"""

import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from ml_pipeline.core.types import Classification, Detection, ModelInfo
from ml_pipeline.schemas.analysis import AnalyzeResponse
from ml_pipeline.services.analysis import analyze_images
from ml_pipeline.services.classification import classify_species
from ml_pipeline.services.detection import detect_animals
from ml_pipeline.services.session import ModelConfig, Session
from tests.service_support import (
    ANIMAL_BOX,
    CLASSIFIER_INFO,
    DETECTOR_INFO,
    HUMAN_BOX,
    RED_TAXON,
    write_broken_detector_config,
    write_non_image,
    write_truncated_jpeg,
    write_two_colour_image,
)


@pytest.fixture
def two_colour_image(watch_folder) -> str:
    """Path, relative to the watch folder, of a PNG whose left half is red and right half is blue."""
    write_two_colour_image(watch_folder / "two_colour.png")
    return "two_colour.png"


# -------------------------------------------------------------- detection / classification


def test_detect_animals_returns_the_detectors_labelled_detections(service_session):
    """The given detector's detections, sorted, labelled and not yet classified."""
    detections = detect_animals(
        service_session.detector, Image.new("RGB", (16, 8), (0, 255, 0))
    )

    assert [d.detected_class for d in detections] == ["animal", "human"]
    assert [d.confidence for d in detections] == pytest.approx([0.9, 0.8])
    assert [d.bbox.model_dump() for d in detections] == [ANIMAL_BOX, HUMAN_BOX]
    assert all(isinstance(d, Detection) and d.classifications == [] for d in detections)


def test_classify_species_returns_the_classifiers_classifications(service_session):
    """A red crop is classified as the red taxon, with its configured taxonomy."""
    classifications = classify_species(
        service_session.classifier, Image.new("RGB", (6, 6), (255, 0, 0))
    )

    assert len(classifications) == 1
    assert isinstance(classifications[0], Classification)
    assert classifications[0].model_dump(include=set(RED_TAXON)) == RED_TAXON
    assert classifications[0].confidence > 0.99


# ------------------------------------------------------------------------ analyze_images


def test_only_animal_detections_are_classified_from_their_crop(
    service_session, watch_folder, two_colour_image
):
    """The animal box (red half) is cropped and classified as the red taxon only; a crop of
    the wrong region or the whole image would also give blue. The human box keeps []."""
    response = analyze_images([two_colour_image], service_session, watch_folder)

    assert isinstance(response, AnalyzeResponse)
    (result,) = response.results
    animal, human = result.detections
    assert animal.detected_class == "animal"
    assert animal.bbox.model_dump() == ANIMAL_BOX
    assert [c.model_dump(include=set(RED_TAXON)) for c in animal.classifications] == [
        RED_TAXON
    ]
    assert human.detected_class == "human"
    assert human.classifications == []


def test_results_follow_request_order_with_model_info(service_session, watch_folder):
    """One result per requested path, in request order (duplicates included), each echoing
    the path as sent and naming both models of the session."""
    (watch_folder / "sub").mkdir()
    write_two_colour_image(watch_folder / "first.png")
    write_two_colour_image(watch_folder / "sub" / "second.jpg")
    paths = ["sub/second.jpg", "first.png", "./sub/second.jpg", "sub/second.jpg"]

    response = analyze_images(paths, service_session, watch_folder)

    assert [r.image_path for r in response.results] == paths
    for result in response.results:
        assert result.detection_model == ModelInfo(**DETECTOR_INFO)
        assert result.classification_model == ModelInfo(**CLASSIFIER_INFO)
        assert [d.detected_class for d in result.detections] == ["animal", "human"]


def test_decompression_bomb_is_skipped(
    service_session, watch_folder, two_colour_image, monkeypatch
):
    """An image above Pillow's decompression-bomb limit is left out, not analysed."""
    Image.new("RGB", (40, 40)).save(watch_folder / "bomb.png")
    # 40x40 = 1600 pixels exceeds twice this limit (an error); the 16x8 image stays below it
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300)

    response = analyze_images(
        ["bomb.png", two_colour_image], service_session, watch_folder
    )

    assert [r.image_path for r in response.results] == [two_colour_image]


@settings(
    deadline=None,
    max_examples=25,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    names=st.lists(
        st.sampled_from(
            ["good.png", "other/good.jpg", "missing.png", "notes.jpg", "folder"]
        ),
        max_size=6,
    )
)
def test_results_hold_exactly_the_readable_images_in_request_order(
    service_session, watch_folder, names
):
    """For any mix of readable and unreadable paths, the results are the readable ones, in
    request order, with the paths as sent."""
    (watch_folder / "other").mkdir(exist_ok=True)
    (watch_folder / "folder").mkdir(exist_ok=True)
    write_two_colour_image(watch_folder / "good.png")
    write_two_colour_image(watch_folder / "other" / "good.jpg")
    write_non_image(watch_folder / "notes.jpg")

    response = analyze_images(names, service_session, watch_folder)

    assert [r.image_path for r in response.results] == [
        n for n in names if n.endswith(("good.png", "good.jpg"))
    ]


@settings(
    deadline=None,
    max_examples=50,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(data=st.data())
def test_paths_outside_the_watch_folder_are_skipped(
    service_session, watch_folder, escaping_paths, data
):
    """Absolute paths, `..` escapes, symlinks to outside and NUL bytes are left out although
    their targets are readable images; the readable image in the same request is analysed."""
    escaping = data.draw(st.lists(escaping_paths, min_size=1, max_size=3))
    write_two_colour_image(watch_folder / "good.png")

    response = analyze_images([*escaping, "good.png"], service_session, watch_folder)

    assert [r.image_path for r in response.results] == ["good.png"]


def test_each_skipped_image_is_logged_as_an_error(
    service_session, watch_folder, two_colour_image, caplog
):
    """One ERROR record per skipped image, "Skipping <path>: <reason>", none for analysed ones."""
    write_non_image(watch_folder / "notes.jpg")
    absolute = str(watch_folder / "notes.jpg")
    skipped = ["missing.jpg", "notes.jpg", absolute, "../outside.png"]

    with caplog.at_level(logging.ERROR, logger="ml_pipeline.services.analysis"):
        analyze_images([two_colour_image, *skipped], service_session, watch_folder)

    records = [r for r in caplog.records if r.name == "ml_pipeline.services.analysis"]
    assert [r.levelno for r in records] == [logging.ERROR] * len(skipped)
    for record, path in zip(records, skipped):
        message = record.getMessage()
        assert message.startswith(f"Skipping {path}: ")
        assert message.removeprefix(f"Skipping {path}: ")


def test_no_readable_image_gives_empty_results(service_session, watch_folder):
    """If no image loads, the response is complete but empty."""
    response = analyze_images(["a.jpg", "b.jpg"], service_session, watch_folder)
    assert response.results == []


def test_truncated_image_is_analysed(service_session, watch_folder):
    """A truncated JPEG is analysed as far as it decodes."""
    write_truncated_jpeg(watch_folder / "truncated.jpg")

    (result,) = analyze_images(["truncated.jpg"], service_session, watch_folder).results

    assert [d.detected_class for d in result.detections] == ["animal", "human"]


def test_model_errors_are_not_turned_into_skips(
    service_configs, watch_folder, two_colour_image, tmp_path
):
    """Only loading errors skip an image; a model that breaks its contract is a server
    fault and propagates (the API answers 500)."""
    _, classifier_config = service_configs
    session = Session.build(
        ModelConfig.from_file(write_broken_detector_config(tmp_path)),
        ModelConfig.from_file(classifier_config),
    )
    with pytest.raises(ValueError):
        analyze_images([two_colour_image], session, watch_folder)
