"""Behavioural tests for the model abstractions (`ml_pipeline.core.detector` / `.classifier`).

The abstractions are exercised through minimal fake backends that return given tensors from their
raw hooks, so everything the abstractions add (image checks, confidence limit, ordering, label
map, taxonomy rollup) is tested without any real model.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.types import Classification, ModelMeta, Taxon
from tests.taxonomy_support import deepest_rank, probability_vector, weighted_taxa

PROPERTY_SETTINGS = settings(deadline=None, max_examples=50)

LABELS = ["animal", "human", "vehicle"]
# values that are exactly representable in float32, so ties and limits are exact
COARSE_UNIT_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]

# a float32 in [0, 1]; the coarse values make ties between scores frequent
unit_floats = st.floats(0.0, 1.0, width=32) | st.sampled_from(COARSE_UNIT_VALUES)


class FakeDetector(Detector):
    """A detector whose backend returns the given raw boxes and counts its calls."""

    def __init__(
        self,
        *,
        meta: ModelMeta,
        scores: list[float],
        box_labels: list[str],
        labels: list[str] = LABELS,
        label_map: dict[str, str] | None = None,
    ):
        super().__init__(meta=meta, labels=labels, label_map=label_map or {})
        # box i has x_min == i / 20, which identifies it in the output
        self.xyxy = torch.tensor(
            [[i / 20, 0.0, i / 20 + 0.05, 0.5] for i in range(len(scores))],
            dtype=torch.float32,
        ).reshape(-1, 4)
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.box_labels = box_labels
        self.calls = 0

    def _raw_boxes(self, image):
        """The configured boxes, scores and model labels."""
        self.calls += 1
        return self.xyxy, self.scores, self.box_labels


class FakeClassifier(Classifier):
    """A classifier whose backend returns the given probabilities and counts its calls."""

    def __init__(
        self,
        *,
        meta: ModelMeta,
        classes: list[Taxon],
        probabilities: list[float] | torch.Tensor | None = None,
    ):
        super().__init__(meta=meta, classes=classes)
        if probabilities is None:
            probabilities = [1 / len(classes)] * len(classes)
        self.probabilities = torch.as_tensor(probabilities, dtype=torch.float32)
        self.calls = 0

    def _probabilities(self, image):
        """The configured probability vector."""
        self.calls += 1
        return self.probabilities


@pytest.fixture(scope="module")
def image() -> Image.Image:
    """An RGB image; the fakes ignore its content."""
    return Image.new("RGB", (8, 8), (10, 200, 30))


def species(name: str) -> Taxon:
    """A species of the genus Rattus."""
    return Taxon(
        kingdom="Animalia",
        phylum="Chordata",
        class_name="Mammalia",
        order="Rodentia",
        family="Muridae",
        genus="Rattus",
        species=name,
    )


# ------------------------------------------------------------------------- ModelMeta


def test_model_meta_is_immutable(make_meta):
    """A model's metadata cannot be changed after construction."""
    meta = make_meta(0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        meta.conf_limit = 0.9
    assert meta.conf_limit == 0.5


# ------------------------------------------------------------------------- Detector


@st.composite
def raw_detector_boxes(draw) -> tuple[list[float], list[str]]:
    """Scores and model labels of up to ten backend boxes."""
    boxes = draw(st.lists(st.tuples(unit_floats, st.sampled_from(LABELS)), max_size=10))
    return [score for score, _ in boxes], [label for _, label in boxes]


@PROPERTY_SETTINGS
@given(boxes=raw_detector_boxes(), conf_limit=unit_floats)
def test_detector_keeps_boxes_from_the_limit_in_descending_order(
    image, make_meta, boxes, conf_limit
):
    """Exactly the boxes with score >= conf_limit come back, by descending score, and equal
    scores keep the backend's order. Scores, boxes and labels stay aligned."""
    scores, box_labels = boxes
    detector = FakeDetector(
        meta=make_meta(conf_limit), scores=scores, box_labels=box_labels
    )

    kept_scores, detections = detector.predict(image)

    # sorted() is stable, so ties keep the index order
    expected = sorted(
        (i for i, score in enumerate(scores) if score >= conf_limit),
        key=lambda i: -scores[i],
    )
    assert kept_scores.tolist() == [scores[i] for i in expected]
    assert kept_scores.device.type == "cpu"
    assert [d.confidence for d in detections] == [scores[i] for i in expected]
    assert [d.detected_class for d in detections] == [box_labels[i] for i in expected]
    assert [d.bbox.x_min for d in detections] == pytest.approx(
        [i / 20 for i in expected]
    )
    assert all(d.classifications == [] for d in detections)


def test_detector_returns_empty_results_without_boxes(image, make_meta):
    """No boxes from the backend: an empty score tensor and no detections."""
    scores, detections = FakeDetector(
        meta=make_meta(0.0), scores=[], box_labels=[]
    ).predict(image)
    assert scores.shape == (0,)
    assert detections == []


def test_detector_keeps_a_score_equal_to_the_limit(image, make_meta):
    """The limit is inclusive."""
    detector = FakeDetector(
        meta=make_meta(0.5), scores=[0.5, 0.25], box_labels=["animal", "human"]
    )
    scores, detections = detector.predict(image)
    assert scores.tolist() == [0.5]
    assert [d.detected_class for d in detections] == ["animal"]


def test_detector_exposes_its_meta_and_labels(make_meta):
    """Metadata is kept as given, labels become a tuple."""
    detector = FakeDetector(meta=make_meta(0.3), scores=[], box_labels=[])
    assert detector.meta == make_meta(0.3)
    assert detector.labels == tuple(LABELS)
    assert detector.label_map == {}


def test_detector_applies_the_label_map(image, make_meta):
    """Mapped labels are renamed in the detections, unmapped ones stay."""
    detector = FakeDetector(
        meta=make_meta(0.0),
        scores=[0.9, 0.8, 0.7],
        box_labels=["animal", "human", "vehicle"],
        label_map={"animal": "rodent", "vehicle": "car"},
    )
    _, detections = detector.predict(image)
    assert [d.detected_class for d in detections] == ["rodent", "human", "car"]


def test_detector_output_labels_apply_the_label_map_without_duplicates(make_meta):
    """Labels merged by the map appear once, in the order of their first label."""
    detector = FakeDetector(
        meta=make_meta(0.0),
        scores=[],
        box_labels=[],
        label_map={"human": "animal", "vehicle": "car"},
    )
    assert list(detector.output_labels) == ["animal", "car"]


def test_detector_output_labels_without_a_map_are_the_labels(make_meta):
    """Without a label map the output labels are the model labels."""
    detector = FakeDetector(meta=make_meta(0.0), scores=[], box_labels=[])
    assert list(detector.output_labels) == LABELS


@pytest.mark.parametrize("label_map", [{"anmal": "rodent"}, {"animal": "x", "": "y"}])
def test_detector_rejects_label_map_keys_that_are_no_labels(make_meta, label_map):
    """A label_map key the model cannot emit is an error at construction, naming the key."""
    unknown = min(set(label_map) - set(LABELS))
    with pytest.raises(ValueError, match="are not labels of this model") as raised:
        FakeDetector(meta=make_meta(0.0), scores=[], box_labels=[], label_map=label_map)
    assert repr(unknown) in str(raised.value)


# ----------------------------------------------------------------------- Classifier


@PROPERTY_SETTINGS
@given(case=weighted_taxa(), data=st.data())
def test_classifier_reports_passing_classes_or_one_higher_level(
    image, make_meta, case, data
):
    """For any gap-free hierarchy and normalised probabilities: if classes pass conf_limit, they
    are the result, descending with ties in class order; otherwise all entries are rolled-up taxa
    that pass the limit and share one rank depth. The probabilities are returned as they are."""
    taxa, weights = case
    total = sum(weights)
    # half a weight step between two integers: no comparison depends on float32 rounding
    conf_limit = (
        data.draw(st.integers(0, total - 1), label="limit weight") + 0.5
    ) / total
    scores = probability_vector(weights)
    classifier = FakeClassifier(
        meta=make_meta(conf_limit), classes=taxa, probabilities=scores
    )

    probabilities, classifications = classifier.predict(image)

    assert torch.equal(probabilities, scores)
    values = scores.tolist()
    passing = sorted(
        (i for i, value in enumerate(values) if value >= conf_limit),
        key=lambda i: -values[i],
    )
    if passing:
        assert classifications == [
            Classification(**taxa[i].model_dump(), confidence=values[i])
            for i in passing
        ]
    else:
        confidences = [c.confidence for c in classifications]
        assert confidences == sorted(confidences, reverse=True)
        # rolled-up sums are float64 and may lie up to a millionth (relative) below the limit
        assert all(c >= conf_limit * (1 - 1e-6) for c in confidences)
        assert len({deepest_rank(c) for c in classifications}) <= 1
        assert all(c.species is None and c.common_name is None for c in classifications)


def test_classifier_orders_passing_classes_descending_with_ties_in_class_order(
    image, make_meta
):
    """Classes at or above the limit come back by descending probability; equal ones keep the
    class order."""
    taxa = [species("a"), species("b"), species("c"), species("d")]
    classifier = FakeClassifier(
        meta=make_meta(0.25), classes=taxa, probabilities=[0.25, 0.5, 0.25, 0.0]
    )
    _, classifications = classifier.predict(image)
    assert [c.species for c in classifications] == ["b", "a", "c"]
    assert [c.confidence for c in classifications] == [0.5, 0.25, 0.25]


def test_classifier_rolls_up_only_if_no_class_passes(image, make_meta):
    """The two Rattus species pass only together, as their genus; the probabilities stay raw."""
    taxa = [species("norvegicus"), species("rattus"), species("other")]
    taxa[2] = taxa[2].model_copy(update={"genus": "Mus"})
    classifier = FakeClassifier(
        meta=make_meta(0.5), classes=taxa, probabilities=[0.35, 0.35, 0.3]
    )

    probabilities, classifications = classifier.predict(image)

    assert probabilities.tolist() == pytest.approx([0.35, 0.35, 0.3])
    (rolled_up,) = classifications
    genus = species("x").model_copy(update={"species": None})
    assert rolled_up.model_dump(exclude={"confidence"}) == genus.model_dump()
    assert rolled_up.confidence == pytest.approx(0.7)


def test_classifier_exposes_its_meta_and_classes(make_meta):
    """Metadata and the taxa per output index are kept as given."""
    taxa = [species("a"), species("b")]
    classifier = FakeClassifier(meta=make_meta(0.3), classes=taxa)
    assert classifier.meta == make_meta(0.3)
    assert classifier.classes == taxa


def test_classifier_requires_classes(make_meta):
    """A classifier without any class is an error."""
    with pytest.raises(ValueError):
        FakeClassifier(meta=make_meta(0.0), classes=[])


def test_classifier_rejects_a_taxonomy_gap(make_meta):
    """An order and a genus without a family is a gap in the taxonomy."""
    gap = Taxon(class_name="Mammalia", order="Rodentia", genus="Rattus")
    with pytest.raises(ValueError, match=r"\bfamily\b"):
        FakeClassifier(meta=make_meta(0.0), classes=[Taxon(common_name="blank"), gap])


# ------------------------------------------------------------------ predict input


@pytest.fixture(params=["detector", "classifier"])
def fake_model(request, make_meta) -> FakeDetector | FakeClassifier:
    """One fake of each abstraction, to check their shared prediction contract."""
    if request.param == "detector":
        return FakeDetector(meta=make_meta(0.0), scores=[0.9], box_labels=["animal"])
    else:
        return FakeClassifier(meta=make_meta(0.0), classes=[species("a"), species("b")])


@pytest.mark.parametrize(
    "not_an_image",
    [
        [Image.new("RGB", (8, 8))],
        "image.jpg",
        Path("image.jpg"),
        np.zeros((8, 8, 3), dtype=np.uint8),
        torch.zeros(3, 8, 8),
        None,
    ],
)
def test_predict_takes_one_pil_image(fake_model, not_an_image):
    """Lists, paths, arrays and tensors are rejected before the backend runs."""
    with pytest.raises(TypeError):
        fake_model.predict(not_an_image)
    assert fake_model.calls == 0


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_predict_rejects_non_rgb_images(fake_model, mode):
    """Image conversion is the caller's job; the backend does not run."""
    with pytest.raises(ValueError):
        fake_model.predict(Image.new(mode, (8, 8)))
    assert fake_model.calls == 0


def test_predict_runs_the_backend_once_for_an_rgb_image(fake_model, image):
    """A valid image reaches the backend exactly once."""
    fake_model.predict(image)
    assert fake_model.calls == 1
