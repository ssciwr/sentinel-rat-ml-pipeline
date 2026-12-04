"""Tests of the SpeciesNet backend (`ml_pipeline.backends.speciesnet`).

They run against SDK stubs (CI must not download the ~500 MB Kaggle model), plus an opt-in
real-model test (`RUN_SPECIESNET_INTEGRATION=1`).
"""

import os
import re
from pathlib import Path

import httpx2
import numpy as np
import pytest
import requests
import torch
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from hypothesis import given
from hypothesis import strategies as st
from kagglehub.exceptions import DataCorruptionError, KaggleApiHTTPError
from PIL import Image
from pydantic import ValidationError

from ml_pipeline.backends.speciesnet import (
    SDK_FILEPATH_PLACEHOLDER,
    SpeciesnetClassifier,
    SpeciesnetDetector,
)
from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.types import ModelInfo, Taxon
from ml_pipeline.registry import ModelRegistry
from ml_pipeline.session.session import ConfigSource, SessionConfigError, build_session
from tests.support.property_settings import PROPERTY_SETTINGS
from tests.support.taxonomy import TaxonomyKit

SPECIESNET_V403B = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
SPECIESNET_V403A = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
# smallest float32 >= 0.01 (SpeciesNet's score floor); 0.01 itself is not representable in float32
SPECIESNET_FLOOR_F32 = float(np.nextafter(np.float32(0.01), np.float32(1.0)))


def speciesnet_config(model_kit, role: str, **overrides) -> dict:
    """A SpeciesNet config with the default model, with optional additions and overrides."""
    return {
        "type": f"Speciesnet{role.capitalize()}",
        "info": model_kit.INFO,
        "preprocessing": {},
        "conf_limit": 0.1,
    } | overrides


# --------------------------------------------------------------------- detector (stub)


def make_speciesnet_stub(detections: list[dict]):
    """Create a stand-in for `speciesnet.detector.SpeciesNetDetector`.

    It mimics the SDK surface used by the pipeline: construction from a model name,
    `device` / `model` attributes (initially not on CPU, like a GPU host), and
    `preprocess(PIL image)` / `predict(filepath, preprocessed)` returning SDK-shaped
    detections (relative [x_min, y_min, width, height] boxes, sorted by confidence).
    `predict` only accepts what `preprocess` returned, so skipping the SDK's own
    preprocessing fails. Every instance records the filepaths `predict` received.
    """
    instances = []

    class Preprocessed:
        """Marker for the output of the stub's `preprocess`."""

        def __init__(self, image):
            self.image = image

    class RecordingModule(torch.nn.Linear):
        """A tiny model that records whether it was moved (`.to()` / `.cpu()` both apply)."""

        moved = False

        def _apply(self, fn, recurse=True):
            self.moved = True
            return super()._apply(fn, recurse)

    class StubSpeciesNetDetector:
        """Stand-in for the SDK detector component."""

        def __init__(self, model_name, force_model_download=False):
            self.model_name = model_name
            self.device = "cuda"
            self.model = RecordingModule(2, 2)
            self.filepaths = []
            instances.append(self)

        def preprocess(self, img):
            """Accept only RGB PIL images, as the SDK does."""
            assert isinstance(img, Image.Image) and img.mode == "RGB"
            return Preprocessed(img)

        def predict(self, filepath, img):
            """Return the configured detections, sorted by confidence like the SDK."""
            assert isinstance(img, Preprocessed), (
                "predict must get the output of preprocess"
            )
            self.filepaths.append(filepath)
            ordered = sorted(detections, key=lambda d: d["conf"], reverse=True)
            return {"filepath": filepath, "detections": [dict(d) for d in ordered]}

    StubSpeciesNetDetector.instances = instances
    return StubSpeciesNetDetector


def _sdk_detection(label: str, conf: float, bbox: list[float]) -> dict:
    """One detection in the SpeciesNet SDK output format."""
    category = {"animal": "1", "human": "2", "vehicle": "3"}[label]
    return {"category": category, "label": label, "conf": conf, "bbox": bbox}


@st.composite
def sdk_detections(draw):
    """SDK-valid detections: boxes inside the image (the SDK clips), unique confidences."""
    count = draw(st.integers(min_value=0, max_value=6))
    # float32 values: the pipeline holds scores in float32 tensors, so ties and limits must be
    # decided in float32, too
    confs = draw(
        st.lists(
            st.floats(min_value=SPECIESNET_FLOOR_F32, max_value=1.0, width=32),
            min_size=count,
            max_size=count,
            unique=True,
        )
    )
    detections = []
    for conf in confs:
        x = draw(st.floats(min_value=0.0, max_value=1.0))
        y = draw(st.floats(min_value=0.0, max_value=1.0))
        w = draw(st.floats(min_value=0.0, max_value=1.0 - x))
        h = draw(st.floats(min_value=0.0, max_value=1.0 - y))
        label = draw(st.sampled_from(["animal", "human", "vehicle"]))
        detections.append(_sdk_detection(label, conf, [x, y, w, h]))
    return detections


@PROPERTY_SETTINGS
@given(
    detections=sdk_detections(),
    conf_limit=st.floats(min_value=SPECIESNET_FLOOR_F32, max_value=1.0, width=32),
)
def test_speciesnet_returns_labelled_boxes_as_xyxy(
    colour_images, detections, conf_limit, build_speciesnet_detector
):
    """All boxes >= conf_limit survive with their SDK label, converted from xywh to xyxy,
    sorted by score, and within the image."""
    model = build_speciesnet_detector(detections, conf_limit=conf_limit)
    result = model.predict(colour_images[0])

    expected = sorted(
        (d for d in detections if d["conf"] >= conf_limit),
        key=lambda d: d["conf"],
        reverse=True,
    )
    assert [d.confidence for d in result] == pytest.approx(
        [d["conf"] for d in expected]
    )
    assert [d.detected_class for d in result] == [d["label"] for d in expected]
    for detection, sdk in zip(result, expected):
        x, y, w, h = sdk["bbox"]
        box = detection.bbox
        assert (box.x_min, box.y_min, box.x_max, box.y_max) == pytest.approx(
            (x, y, x + w, y + h)
        )
        assert -1e-9 <= box.x_min <= box.x_max <= 1.0 + 1e-9
        assert -1e-9 <= box.y_min <= box.y_max <= 1.0 + 1e-9
        assert detection.classifications == []


SDK_DETECTIONS = [
    _sdk_detection("animal", 0.8, [0.1, 0.2, 0.3, 0.4]),
    _sdk_detection("human", 0.9, [0.5, 0.5, 0.2, 0.2]),
    _sdk_detection("vehicle", 0.3, [0.0, 0.0, 0.1, 0.1]),
]


@pytest.fixture(scope="session")
def build_speciesnet_detector(make_meta):
    """A builder of SpeciesNet models around SDK stubs, with metadata from `make_meta`."""

    def build_speciesnet_detector(
        detections: list[dict] | None = None,
        *,
        conf_limit: float = 0.1,
        label_map: dict[str, str] | None = None,
        sdk=None,
    ) -> SpeciesnetDetector:
        """Construct a SpeciesnetDetector directly around an SDK stub (no loading, no patching)."""
        if sdk is None:
            stub = make_speciesnet_stub(
                SDK_DETECTIONS if detections is None else detections
            )
            sdk = stub("stub-model")
        return SpeciesnetDetector(
            meta=make_meta(conf_limit), sdk=sdk, label_map=label_map or {}
        )

    return build_speciesnet_detector


@pytest.fixture
def speciesnet_stub(monkeypatch):
    """Patch the SDK detector class that `from_config` loads with the stub."""
    stub = make_speciesnet_stub(SDK_DETECTIONS)
    monkeypatch.setattr("ml_pipeline.backends.speciesnet.SpeciesNetDetector", stub)
    return stub


def test_speciesnet_gets_a_default_card(speciesnet_stub, model_kit):
    """The model's card is built from its info and weights."""
    model = model_kit.build(speciesnet_config(model_kit, "detector"))
    assert type(model.meta.info) is ModelInfo
    assert model.meta.info == ModelInfo(**model_kit.INFO)
    assert (
        model.meta.card
        == f"# tiny-model\n\nVersion: 0\n\ntest model\n\nWeights: {model.meta.weights}\n"
    )


def test_speciesnet_label_set(build_speciesnet_detector):
    """SpeciesNet's detector emits exactly these labels."""
    assert build_speciesnet_detector().labels == ("animal", "human", "vehicle")


def test_speciesnet_keeps_human_and_vehicle(colour_images, build_speciesnet_detector):
    """Humans and vehicles are returned with their SDK label, not dropped."""
    model = build_speciesnet_detector()
    detections = model.predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["human", "animal", "vehicle"]
    assert [d.confidence for d in detections] == pytest.approx([0.9, 0.8, 0.3])


def test_speciesnet_label_map(colour_images, build_speciesnet_detector):
    """label_map renames SDK labels like any other detector's."""
    model = build_speciesnet_detector(label_map={"human": "person"})
    detections = model.predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["person", "animal", "vehicle"]


def test_speciesnet_label_map_with_unknown_label_raises(build_speciesnet_detector):
    """Only animal, human and vehicle can be mapped."""
    with pytest.raises(ValueError, match="person"):
        build_speciesnet_detector(label_map={"person": "human"})


def test_speciesnet_gets_a_placeholder_filepath(
    colour_images, build_speciesnet_detector
):
    """Models receive no paths; the SDK, which only echoes its filepath, gets the placeholder."""
    sdk = make_speciesnet_stub(SDK_DETECTIONS)("stub-model")
    model = build_speciesnet_detector(sdk=sdk)
    model.predict(colour_images[0])
    model.predict(colour_images[1])
    expected = SDK_FILEPATH_PLACEHOLDER
    assert sdk.filepaths == [expected, expected]


def test_speciesnet_defaults_to_v403b(speciesnet_stub, model_kit):
    """Without model_path the pinned SpeciesNet v4.0.3b Kaggle model is requested."""
    model_kit.build(speciesnet_config(model_kit, "detector"))
    assert speciesnet_stub.instances[-1].model_name == SPECIESNET_V403B


@pytest.mark.parametrize(
    "model_path", ["./models/speciesnet/", "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"]
)
def test_speciesnet_passes_model_path_unchanged(speciesnet_stub, model_path, model_kit):
    """Local folders and Kaggle ids reach the SDK exactly as configured."""
    model_kit.build(speciesnet_config(model_kit, "detector", model_path=model_path))
    assert speciesnet_stub.instances[-1].model_name == model_path


def test_speciesnet_runs_on_cpu(speciesnet_stub, model_kit):
    """The SDK picks its own device (the stub pretends CUDA); the pipeline forces CPU."""
    model_kit.build(speciesnet_config(model_kit, "detector"))
    detector = speciesnet_stub.instances[-1]
    assert detector.device == "cpu"
    assert detector.model.moved
    assert all(p.device.type == "cpu" for p in detector.model.parameters())


@pytest.mark.parametrize("role", ["detector", "classifier"])
@pytest.mark.parametrize(
    "hub_args",
    [
        {"hf_repo": "org/speciesnet"},
        {"hf_repo": "org/speciesnet", "hf_filename": "m.pt"},
    ],
    ids=["repo_only", "repo_and_filename"],
)
def test_speciesnet_config_refuses_hf_repo(hub_stub, role, hub_args, model_kit):
    """hf_repo/hf_filename fetch one file, but a SpeciesNet model is a folder."""
    reason = re.escape(
        "hf_repo + hf_filename fetch a single file, but a SpeciesNet model is a folder"
    )
    with pytest.raises(ValidationError, match=reason):
        model_kit.parse(speciesnet_config(model_kit, role, **hub_args))
    assert hub_stub == []


@pytest.mark.parametrize("role", ["detector", "classifier"])
@pytest.mark.parametrize("key", ["hf_filename", "hf_revision"])
def test_speciesnet_config_rejects_stray_hub_arguments(role, key, model_kit):
    """Without hf_repo, the other Hub arguments are not silently ignored."""
    with pytest.raises(ValidationError, match=key):
        model_kit.parse(speciesnet_config(model_kit, role, **{key: "x"}))


@pytest.mark.parametrize("role", ["detector", "classifier"])
@pytest.mark.parametrize(
    "preprocessing", [{"resize": {"size": [16, 16]}}, 3, ["resize"]]
)
def test_speciesnet_config_requires_empty_preprocessing(role, preprocessing, model_kit):
    """SpeciesNet preprocesses images itself."""
    with pytest.raises(ValidationError, match="preprocessing"):
        model_kit.parse(speciesnet_config(model_kit, role, preprocessing=preprocessing))


@pytest.mark.parametrize("conf_limit", [0.0, 0.005, "0.5", None])
def test_speciesnet_detector_config_rejects_invalid_conf_limits(conf_limit, model_kit):
    """The SDK has a 0.01 score floor; non-numbers are rejected like for every model."""
    with pytest.raises(ValidationError, match="conf_limit"):
        model_kit.parse(speciesnet_config(model_kit, "detector", conf_limit=conf_limit))


def test_speciesnet_classifier_config_has_no_score_floor(model_kit):
    """Only the SDK detector drops low scores; the classifier accepts any limit in [0, 1]."""
    assert (
        model_kit.parse(
            speciesnet_config(model_kit, "classifier", conf_limit=0.0)
        ).conf_limit
        == 0
    )


def test_speciesnet_accepts_its_score_floor(speciesnet_stub, model_kit):
    """conf_limit 0.01, the SDK's floor itself, is valid."""
    model_kit.build(speciesnet_config(model_kit, "detector", conf_limit=0.01))
    assert len(speciesnet_stub.instances) == 1


@pytest.mark.parametrize("preprocessing", [{}, None])
def test_speciesnet_accepts_empty_preprocessing(
    speciesnet_stub, preprocessing, model_kit
):
    """An empty preprocessing node, `{}` or YAML null, is accepted."""
    model_kit.build(
        speciesnet_config(model_kit, "detector", preprocessing=preprocessing)
    )
    assert len(speciesnet_stub.instances) == 1


def test_speciesnet_weights_name_the_default_model(speciesnet_stub, model_kit):
    """Without model_path, the weights are the pinned default Kaggle model."""
    model = model_kit.build(speciesnet_config(model_kit, "detector"))
    assert model.meta.weights == SPECIESNET_V403B


def test_a_config_file_builds_speciesnet(speciesnet_stub, tmp_path, model_kit):
    """`type: SpeciesnetDetector` builds SpeciesNet, which needs no weights source."""
    config = {
        "type": "SpeciesnetDetector",
        "info": model_kit.INFO,
        "preprocessing": {},
        "conf_limit": 0.1,
    }
    model = model_kit.build_from_file(
        model_kit.write_config(tmp_path / "speciesnet.yaml", config)
    )
    assert type(model) is SpeciesnetDetector
    assert speciesnet_stub.instances[-1].model_name == SPECIESNET_V403B


# --------------------------------------------------------------------- SDK downloads


def _hub_http_error() -> HfHubHTTPError:
    """The Hub's error for an HTTP error response."""
    request = httpx2.Request("GET", "https://huggingface.co/api/models/org/speciesnet")
    return HfHubHTTPError(
        "500 from the Hub", response=httpx2.Response(500, request=request)
    )


HF_MODEL_PATH = "hf:org/speciesnet"


@pytest.mark.parametrize("role", ["detector", "classifier"])
@pytest.mark.parametrize(
    ("model_path", "error"),
    [
        (SPECIESNET_V403A, requests.ConnectionError("network unreachable")),
        (SPECIESNET_V403A, requests.HTTPError("503 from GitHub")),
        (SPECIESNET_V403A, KaggleApiHTTPError("404 resource not found")),
        (SPECIESNET_V403A, DataCorruptionError("checksum mismatch")),
        (HF_MODEL_PATH, httpx2.ConnectError("network unreachable")),
        (HF_MODEL_PATH, LocalEntryNotFoundError("no cached snapshot")),
        (HF_MODEL_PATH, _hub_http_error()),
    ],
    ids=[
        "connection",
        "http",
        "kaggle_http",
        "kaggle_corrupted",
        "hf_network",
        "hf_no_cached_snapshot",
        "hf_http",
    ],
)
def test_speciesnet_failed_download_is_a_weights_download_error(
    monkeypatch, model_kit, role, model_path, error
):
    """A failed download inside the SDK (Kaggle, GitHub or an `hf:` id) is a
    WeightsDownloadError naming the model and the cause."""

    def failing_sdk(model_name, **kwargs):
        raise error

    monkeypatch.setattr(
        f"ml_pipeline.backends.speciesnet.SpeciesNet{role.capitalize()}", failing_sdk
    )
    config = speciesnet_config(model_kit, role, model_path=model_path)

    with pytest.raises(WeightsDownloadError, match=re.escape(model_path)) as raised:
        model_kit.build(config)

    assert raised.value.__cause__ is error
    assert str(error) in str(raised.value)


def test_speciesnet_local_folder_with_missing_file_is_a_config_error(
    model_kit, tmp_path
):
    """A local model folder lacking a file is not a download failure: the actual SDK's
    FileNotFoundError becomes a SessionConfigError."""
    detector, classifier = (
        ConfigSource.from_request(
            speciesnet_config(model_kit, role, model_path=str(tmp_path))
        )
        for role in ("detector", "classifier")
    )
    with pytest.raises(SessionConfigError, match="FileNotFoundError.*info.json"):
        build_session(detector, classifier, ModelRegistry.lookup)


# ------------------------------------------------------------------- classifier (stub)


# SDK label lines: uuid;class;order;family;genus;species;common name. As in the real label file,
# two labels (u0, u3) differ only in their uuid, and one (u4) has no common name.
SPECIESNET_LABELS = [
    "u0;mammalia;rodentia;sciuridae;;;sciuridae family",
    "u1;mammalia;rodentia;muridae;rattus;norvegicus;brown rat",
    "u2;;;;;;blank",
    "u3;mammalia;rodentia;sciuridae;;;sciuridae family",
    "u4;aves;passeriformes;;;;",
]


SCIURIDAE = Taxon(
    class_name="mammalia",
    order="rodentia",
    family="sciuridae",
    common_name="sciuridae family",
)


SPECIESNET_TAXA = [
    SCIURIDAE,
    Taxon(
        class_name="mammalia",
        order="rodentia",
        family="muridae",
        genus="rattus",
        species="norvegicus",
        common_name="brown rat",
    ),
    Taxon(common_name="blank"),
    SCIURIDAE,
    Taxon(class_name="aves", order="passeriformes"),
]


# by label index; the SDK reports them sorted by score (1, 3, 0, 4, 2), so index order must be restored
SPECIESNET_SCORES = [0.15, 0.4, 0.05, 0.3, 0.1]


def make_speciesnet_classifier_stub(
    model_type: str = "always_crop",
    labels: list[str] | None = None,
    scores: list[float] | None = None,
):
    """Create a stand-in for `speciesnet.classifier.SpeciesNetClassifier`.

    It mimics the SDK surface used by the pipeline: construction from a model name with a
    `device` argument, `model_info.type_`, the `labels` index -> label line mapping,
    `preprocess(PIL image, bboxes)` returning one marker per box, and
    `predict(filepath, preprocessed, num_classes)` returning SDK-shaped classifications (labels
    and scores sorted by score). Instances record the bboxes, filepaths and num_classes they got.
    `labels` and `scores` default to SPECIESNET_LABELS / SPECIESNET_SCORES.
    """
    labels = SPECIESNET_LABELS if labels is None else labels
    scores = SPECIESNET_SCORES if scores is None else scores
    instances = []

    class Preprocessed:
        """Marker for one crop produced by the stub's `preprocess`."""

        def __init__(self, image, bbox):
            self.image = image
            self.bbox = bbox

    class StubModelInfo:
        """The SDK's ModelInfo, reduced to the model type."""

        type_ = model_type

    class StubSpeciesNetClassifier:
        """Stand-in for the SDK classifier component."""

        def __init__(
            self,
            model_name,
            target_species_txt=None,
            device=None,
            force_model_download=False,
        ):
            self.model_name = model_name
            self.device = device
            self.model_info = StubModelInfo()
            self.labels = dict(enumerate(labels))
            self.bboxes = []
            self.filepaths = []
            self.num_classes = []
            instances.append(self)

        def preprocess(self, img, bboxes=None, resize=True):
            """Accept only RGB PIL images; return one crop per box, as `always_crop` does."""
            assert isinstance(img, Image.Image) and img.mode == "RGB"
            self.bboxes.append(list(bboxes or []))
            return [Preprocessed(img, bbox) for bbox in bboxes or []]

        def predict(self, filepath, imgs, num_classes=5):
            """Return the scores of every crop, sorted by score like the SDK."""
            assert imgs and all(isinstance(img, Preprocessed) for img in imgs)
            self.filepaths.append(filepath)
            self.num_classes.append(num_classes)
            order = sorted(range(len(labels)), key=lambda i: scores[i], reverse=True)
            if num_classes is not None:
                order = order[:num_classes]
            classification = {
                "classes": [labels[i] for i in order],
                "scores": [scores[i] for i in order],
            }
            return {
                "filepath": filepath,
                "classifications_list": [classification for _ in imgs],
            }

    StubSpeciesNetClassifier.instances = instances
    return StubSpeciesNetClassifier


@pytest.fixture
def speciesnet_classifier_stub(monkeypatch):
    """Install a SpeciesNet classifier stub for an `always_crop` model."""
    stub = make_speciesnet_classifier_stub()
    monkeypatch.setattr("ml_pipeline.backends.speciesnet.SpeciesNetClassifier", stub)
    return stub


def make_speciesnet_classifier(model_kit, **overrides) -> SpeciesnetClassifier:
    """Parse a config and load a SpeciesnetClassifier from it (for tests that patch the SDK
    class), with test defaults, overridable per test."""
    return model_kit.build(speciesnet_config(model_kit, "classifier", **overrides))


@pytest.fixture(scope="session")
def build_speciesnet_classifier(make_meta):
    """A builder of SpeciesNet models around SDK stubs, with metadata from `make_meta`."""

    def build_speciesnet_classifier(
        *, conf_limit: float = 0.1, sdk=None, **stub_options
    ) -> SpeciesnetClassifier:
        """Construct a SpeciesnetClassifier directly around an SDK stub (no loading, no patching).

        `stub_options` (`model_type`, `labels`, `scores`) configure the stub, see
        `make_speciesnet_classifier_stub`; `sdk` passes a ready stub instance instead.
        """
        if sdk is None:
            sdk = make_speciesnet_classifier_stub(**stub_options)("stub-model")
        return SpeciesnetClassifier(meta=make_meta(conf_limit), sdk=sdk)

    return build_speciesnet_classifier


def test_speciesnet_classifier_taxonomy_comes_from_the_labels(
    build_speciesnet_classifier,
):
    """Each label line becomes a Taxon; empty fields (no genus, no common name, no taxonomy at
    all) are None."""
    assert build_speciesnet_classifier().classes == SPECIESNET_TAXA


@pytest.mark.parametrize(("conf_limit", "count"), [(0.0, 4), (0.1, 3)])
def test_speciesnet_classifier_pairs_each_label_with_its_score(
    colour_images, conf_limit, count, build_speciesnet_classifier
):
    """Each score belongs to the taxonomy of its label index, not of its position in the SDK's
    score order, and labels that differ only in their uuid are one entry with their summed
    score; the result holds the taxa >= conf_limit, sorted."""
    classifications = build_speciesnet_classifier(conf_limit=conf_limit).predict(
        colour_images[0]
    )

    assert [c.confidence for c in classifications] == pytest.approx(
        [0.45, 0.4, 0.1, 0.05][:count]
    )
    assert [c.model_dump(exclude={"confidence"}) for c in classifications] == [
        taxon.model_dump()
        for taxon in [
            SCIURIDAE,
            SPECIESNET_TAXA[1],
            SPECIESNET_TAXA[4],
            SPECIESNET_TAXA[2],
        ][:count]
    ]


@st.composite
def labelled_scores(draw):
    """SDK label lines (unique uuids, taxa repeating so some differ only by uuid) and float32 scores."""
    count = draw(st.integers(min_value=1, max_value=8))
    labels = [
        f"u{i};mammalia;rodentia;muridae;genus{i % 3};;name{i % 3}"
        for i in range(count)
    ]
    scores = draw(
        st.lists(st.floats(0.0, 1.0, width=32), min_size=count, max_size=count)
    )
    return labels, scores


@PROPERTY_SETTINGS
@given(case=labelled_scores(), conf_limit=st.floats(0.0, 1.0, width=32))
def test_speciesnet_classifier_reorders_and_filters_any_scores(
    colour_images, case, conf_limit, build_speciesnet_classifier, payload_checks
):
    """For any labels and scores (ties included): at conf_limit 0 every labelled taxon is
    listed with its summed score, descending with ties in label order. If any sum passes
    conf_limit, the classifications are exactly those entries, otherwise only rolled-up
    entries >= conf_limit. The SDK's softmax scores are taken as given, so the drawn scores need
    not sum to 1."""
    labels, scores = case
    classifications, everything = [
        build_speciesnet_classifier(
            labels=labels, scores=scores, conf_limit=limit
        ).predict(colour_images[0])
        for limit in (conf_limit, 0.0)
    ]

    taxa = [
        Taxon(
            class_name="mammalia",
            order="rodentia",
            family="muridae",
            genus=label.split(";")[4],
            common_name=label.split(";")[6],
        )
        for label in labels
    ]
    payload_checks.each_taxon_once(everything, taxa, scores)
    passing = payload_checks.reaching(everything, conf_limit)
    if passing:
        assert classifications == passing
    else:
        confidences = [c.confidence for c in classifications]
        assert confidences == sorted(confidences, reverse=True)
        payload_checks.all_reach(classifications, conf_limit)
        assert all(c.species is None and c.common_name is None for c in classifications)


def test_speciesnet_classifier_merges_labels_that_differ_only_in_their_uuid(
    colour_images, build_speciesnet_classifier
):
    """Neither sciuridae label passes on its own, their common taxon does with both scores."""
    (merged,) = build_speciesnet_classifier(conf_limit=0.42).predict(colour_images[0])

    assert merged.model_dump(exclude={"confidence"}) == SCIURIDAE.model_dump()
    assert merged.confidence == pytest.approx(0.45)


def test_speciesnet_classifier_rolls_up_when_no_class_passes(
    colour_images, build_speciesnet_classifier
):
    """No taxon passes on its own: the label taxonomy is summed upward, here to the order of
    the muridae and sciuridae classes."""
    (rolled_up,) = build_speciesnet_classifier(conf_limit=0.5).predict(colour_images[0])

    order = Taxon(class_name="mammalia", order="rodentia")
    assert rolled_up.model_dump(exclude={"confidence"}) == order.model_dump()
    assert rolled_up.confidence == pytest.approx(0.85)


def _label_line(index: int, taxon: Taxon) -> str:
    """The SDK label line of a taxon (which has no kingdom or phylum field)."""
    fields = (
        taxon.class_name,
        taxon.order,
        taxon.family,
        taxon.genus,
        taxon.species,
        taxon.common_name,
    )
    return ";".join([f"u{index}", *(field or "" for field in fields)])


@PROPERTY_SETTINGS
@given(case=TaxonomyKit.weighted_taxa(), data=st.data())
def test_speciesnet_classifier_reports_passing_classes_or_one_higher_level(
    colour_images, case, data, build_speciesnet_classifier, payload_checks, taxonomy
):
    """For any gap-free hierarchy and normalised probabilities: if taxa pass conf_limit, they
    are the result, as without a rollup; otherwise all entries pass it and share one rank depth."""
    drawn_taxa, weights = case
    taxa = [
        taxon.model_copy(update={"kingdom": None, "phylum": None})
        for taxon in drawn_taxa
    ]
    labels = [_label_line(index, taxon) for index, taxon in enumerate(taxa)]
    total = sum(weights)
    conf_limit = (
        data.draw(st.integers(0, total - 1), label="limit weight") + 0.5
    ) / total
    scores = taxonomy.probability_vector(weights).tolist()
    classifications, everything = [
        build_speciesnet_classifier(
            labels=labels, scores=scores, conf_limit=limit
        ).predict(colour_images[0])
        for limit in (conf_limit, 0.0)
    ]

    payload_checks.each_taxon_once(everything, taxa, scores)
    passing = [c for c in everything if c.confidence >= conf_limit]
    if passing:
        assert classifications == passing
    else:
        payload_checks.all_reach(classifications, conf_limit)
        assert len({taxonomy.deepest_rank(c) for c in classifications}) <= 1
        assert all(c.species is None and c.common_name is None for c in classifications)


def test_speciesnet_classifier_asks_for_all_classes_of_the_whole_crop(
    colour_images, build_speciesnet_classifier
):
    """The SDK gets the whole crop as its only box, every class's score, and the placeholder
    filepath (models receive no paths)."""
    sdk = make_speciesnet_classifier_stub()("stub-model")
    build_speciesnet_classifier(sdk=sdk).predict(colour_images[0])

    ((bbox,),) = sdk.bboxes
    assert (bbox.xmin, bbox.ymin, bbox.width, bbox.height) == (0.0, 0.0, 1.0, 1.0)
    assert sdk.num_classes == [None]
    assert sdk.filepaths == [SDK_FILEPATH_PLACEHOLDER]


def test_speciesnet_classifier_runs_on_cpu_with_the_default_model(
    speciesnet_classifier_stub, model_kit
):
    """The SDK gets device="cpu" and, without model_path, the pinned v4.0.3a crop classifier."""
    model = make_speciesnet_classifier(model_kit)
    sdk = speciesnet_classifier_stub.instances[-1]
    assert sdk.device == "cpu"
    assert sdk.model_name == SPECIESNET_V403A
    assert model.meta.weights == SPECIESNET_V403A


def test_speciesnet_classifier_passes_model_path_unchanged(
    speciesnet_classifier_stub, model_kit
):
    """A configured model folder or Kaggle id reaches the SDK as given."""
    model = make_speciesnet_classifier(model_kit, model_path="./models/speciesnet/")
    assert speciesnet_classifier_stub.instances[-1].model_name == "./models/speciesnet/"
    assert model.meta.weights == "./models/speciesnet/"


def test_speciesnet_classifier_rejects_malformed_label_lines(
    build_speciesnet_classifier,
):
    """A label file whose lines are not `uuid;class;order;family;genus;species;common name` is an error."""
    with pytest.raises(ValueError, match="7"):
        build_speciesnet_classifier(labels=["u0;mammalia;rodentia"], scores=[1.0])


def test_speciesnet_classifier_rejects_duplicate_label_lines(
    build_speciesnet_classifier,
):
    """Scores are matched to classes by label line, so lines must be unique."""
    duplicated = "u0;mammalia;rodentia;muridae;rattus;rattus;house rat"
    with pytest.raises(ValueError, match="unique"):
        build_speciesnet_classifier(labels=[duplicated, duplicated], scores=[0.5, 0.5])


def test_speciesnet_classifier_rejects_a_taxonomy_gap(build_speciesnet_classifier):
    """A label with an order and a genus but no family is a gap; the error names the class index
    and the missing rank."""
    with pytest.raises(ValueError, match="class index 1 has a gap: family"):
        build_speciesnet_classifier(
            labels=["u0;;;;;;blank", "u1;mammalia;rodentia;;rattus;;"],
            scores=[0.5, 0.5],
        )


def _incomplete_info_json(*args, **kwargs):
    """Stand-in for an SDK constructor reading a local model folder whose info.json lacks a key."""
    raise KeyError("classifier_labels")


@pytest.mark.parametrize(
    ("sdk_class", "make_model"),
    [
        (
            "SpeciesNetDetector",
            lambda model_kit: model_kit.build(speciesnet_config(model_kit, "detector")),
        ),
        ("SpeciesNetClassifier", make_speciesnet_classifier),
    ],
)
def test_speciesnet_with_incomplete_info_json_raises_value_error(
    monkeypatch, sdk_class, make_model, model_kit
):
    """A SpeciesNet model folder with an incomplete info.json is an invalid config (ValueError)."""
    monkeypatch.setattr(
        f"ml_pipeline.backends.speciesnet.{sdk_class}", _incomplete_info_json
    )
    with pytest.raises(ValueError, match="info.json"):
        make_model(model_kit)


def test_speciesnet_classifier_rejects_whole_image_models(build_speciesnet_classifier):
    """A `full_image` model (v4.0.3b) expects whole images, not crops: rejected at construction."""
    with pytest.raises(ValueError, match="full_image"):
        build_speciesnet_classifier(model_type="full_image")


@pytest.mark.parametrize(
    ("bad_args", "key"),
    [
        ({"classes": TaxonomyKit.placeholder_taxa(1)}, "classes"),
        ({"conf_limit": 1.5}, "conf_limit"),
    ],
)
def test_speciesnet_classifier_config_rejects_invalid_settings(
    bad_args, key, model_kit, error_fields
):
    """SpeciesNet brings its own taxonomy, and limits lie in [0, 1]."""
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(speciesnet_config(model_kit, "classifier", **bad_args))
    assert key in error_fields(raised.value)


def test_a_config_file_builds_the_speciesnet_classifier(
    speciesnet_classifier_stub, tmp_path, model_kit
):
    """`type: SpeciesnetClassifier` builds the SDK-backed classifier."""
    config = {
        "type": "SpeciesnetClassifier",
        "info": model_kit.INFO,
        "preprocessing": {},
        "conf_limit": 0.05,
    }
    assert (
        type(
            model_kit.build_from_file(
                model_kit.write_config(tmp_path / "speciesnet_cls.yaml", config)
            )
        )
        is SpeciesnetClassifier
    )


# ------------------------------------------------------------------------ real, opt-in


@pytest.mark.speciesnet_integration
def test_real_speciesnet_detects_rodent_and_people(
    ultralytics_images, model_kit, open_rgb
):
    """Real SpeciesNet inference. Run with RUN_SPECIESNET_INTEGRATION=1.

    SPECIESNET_MODEL may name a local model folder or Kaggle id; otherwise the pinned
    default (v4.0.3b) is loaded from the Kaggle cache, downloading it on first use.
    """
    if os.environ.get("RUN_SPECIESNET_INTEGRATION") != "1":
        pytest.skip("Set RUN_SPECIESNET_INTEGRATION=1 to run real SpeciesNet inference")
    model_kwargs = {}
    if "SPECIESNET_MODEL" in os.environ:
        model_kwargs["model_path"] = os.environ["SPECIESNET_MODEL"]

    model = model_kit.build(
        speciesnet_config(model_kit, "detector", conf_limit=0.5, **model_kwargs)
    )
    rodent = model.predict(open_rgb(Path(__file__).parent / "data" / "rodent.jpg"))
    people = model.predict(open_rgb(ultralytics_images["zidane"]))

    assert "animal" in {d.detected_class for d in rodent}
    labels = {d.detected_class for d in people}
    assert "animal" not in labels
    assert "human" in labels
