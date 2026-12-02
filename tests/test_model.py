"""Behavioural tests for the model handling module (`ml_pipeline.models.model`).

Layout follows the plan's test section:
- ONNX models: tiny real graphs in local bundles (tests/tiny_models.py)
- YOLO: the pretrained default models, downloaded once into the pytest cache
- SpeciesNet: an SDK stub (CI must not download the ~500 MB Kaggle model), plus an opt-in
  real-model test (`RUN_SPECIESNET_INTEGRATION=1`)

Models take one in-memory RGB PIL image per `predict` call; loading files is the service's job.
"""

import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from onnx import TensorProto, helper
from PIL import Image, ImageOps
from torchvision.transforms import v2

from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.types import (
    BoundingBox,
    Classification,
    Detection,
    ModelInfo,
    Taxon,
)
from ml_pipeline.models.model import (
    SDK_FILEPATH_PLACEHOLDER,
    OnnxClassifier,
    OnnxDetector,
    SpeciesnetClassifier,
    SpeciesnetDetector,
    YoloClassifier,
    YoloDetector,
    build_model,
    build_transform,
    load_model,
    model_class_of,
    read_config,
    resolve_weights,
)
from tests import tiny_models
from tests.taxonomy_support import deepest_rank, probability_vector, weighted_taxa

PROPERTY_SETTINGS = settings(deadline=None, max_examples=25)

INFO = {"name": "tiny-model", "version": "0", "description": "test model"}

TAXA = [
    {
        "kingdom": "Animalia",
        "phylum": "Chordata",
        "class_name": "Mammalia",
        "order": "Rodentia",
        "family": "Muridae",
        "genus": "Rattus",
        "species": "norvegicus",
        "common_name": "brown rat",
    },
    {
        "kingdom": "Animalia",
        "phylum": "Chordata",
        "class_name": "Mammalia",
        "order": "Rodentia",
        "family": "Muridae",
        "genus": "Rattus",
        "species": "rattus",
        "common_name": "black rat",
    },
    {
        "kingdom": "Animalia",
        "phylum": "Chordata",
        "class_name": "Mammalia",
        "order": "Rodentia",
        "family": "Muridae",
        "genus": "Mus",
        "species": "musculus",
        "common_name": "house mouse",
    },
]

DETECTOR_LABELS = ["animal", "human", "vehicle"]
DETECTOR_ROWS = [
    [0.1, 0.2, 0.4, 0.5, 0.6, 0.0],
    [0.2, 0.1, 0.9, 0.8, 0.95, 1.0],
    [0.3, 0.3, 0.6, 0.6, 0.05, 2.0],
    [
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        -5.0,
    ],  # padding: score 0, arbitrary (even invalid) box and class
]

SPECIESNET_V403B = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
SPECIESNET_V403A = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
# smallest float32 >= 0.01 (SpeciesNet's score floor); 0.01 itself is not representable in float32
SPECIESNET_FLOOR_F32 = float(np.nextafter(np.float32(0.01), np.float32(1.0)))


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    """Session-wide directory for tiny model bundles."""
    return tmp_path_factory.mktemp("model_data")


@pytest.fixture(scope="session")
def colour_images() -> list[Image.Image]:
    """Six 32x32 RGB images of distinct uniform colours, so model outputs differ per image."""
    colours = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (0, 255, 255),
        (40, 40, 40),
    ]
    return [Image.new("RGB", (32, 32), colour) for colour in colours]


def _open_rgb(path: Path) -> Image.Image:
    """Open an image file as an EXIF-transposed RGB image (the service's job in production).

    Same steps as `ml_pipeline.analysis.images.load_image`, kept here on purpose so the model
    tests do not depend on the service layer.
    """
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@pytest.fixture(scope="session")
def colour_classifier_bundle(data_dir: Path) -> Path:
    """A tiny ONNX classifier with an RGB-dependent probability vector."""
    return tiny_models.write_colour_classifier(
        data_dir / "classifier", info=INFO, classes=TAXA
    )


@pytest.fixture
def mutable_classifier_bundle(tmp_path: Path) -> Path:
    """Give each test its own classifier bundle to corrupt or remove files from."""
    return tiny_models.write_colour_classifier(
        tmp_path / "classifier", info=INFO, classes=TAXA
    )


@pytest.fixture(scope="session")
def fixed_detector_bundle(data_dir: Path) -> Path:
    """A real ONNX graph returning DETECTOR_ROWS for each image."""
    return tiny_models.write_constant_bundle(
        data_dir / "detector",
        role="detector",
        info=INFO,
        classes=DETECTOR_LABELS,
        output=[DETECTOR_ROWS],
    )


def _onnx_config(bundle: Path, role: str, **overrides) -> dict:
    """Select a local bundle with optional deployment setting overrides."""
    return {
        "type": f"Onnx{role.capitalize()}",
        "bundle_path": str(bundle),
        "conf_limit": 0.0,
    } | overrides


def placeholder_taxa(count: int) -> list[dict]:
    """Minimal taxonomy entries (genus + species), one per class index."""
    return [{"genus": f"Genus{i}", "species": f"species{i}"} for i in range(count)]


def assert_rolled_up_passes(
    classifications: list[Classification], conf_limit: float
) -> None:
    """Rolled-up sums are float64 and may lie up to one millionth (relative) below conf_limit."""
    assert all(c.confidence >= conf_limit * (1 - 1e-6) for c in classifications)


def assert_classifier_payload(
    probs: torch.Tensor,
    classifications: list[Classification],
    taxa: list[dict],
    conf_limit: float,
    sum_atol: float,
) -> None:
    """Shared classifier invariants for one image: a CPU probability vector over all classes
    summing to 1, and classifications sorted descending. If any class passes conf_limit, they
    are complete w.r.t. it, each carrying the taxonomy and probability of its output index;
    otherwise they can only be rolled-up entries above species level.
    (Species names are unique within every taxonomy used here.)"""
    assert probs.shape == (len(taxa),)
    assert probs.device.type == "cpu"
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=sum_atol)
    confidences = [c.confidence for c in classifications]
    assert confidences == sorted(confidences, reverse=True)
    assert all(isinstance(c, Classification) for c in classifications)
    passing = int((probs >= conf_limit).sum())
    if passing == 0:
        assert_rolled_up_passes(classifications, conf_limit)
        assert all(c.species is None and c.common_name is None for c in classifications)
    else:
        assert all(c >= conf_limit for c in confidences)
        assert len(classifications) == passing
        species = [taxon["species"] for taxon in taxa]
        for classification in classifications:
            index = species.index(classification.species)
            assert classification.confidence == pytest.approx(float(probs[index]))
            assert (
                classification.model_dump(exclude={"confidence"})
                == Taxon(**taxa[index]).model_dump()
            )


def assert_detector_payload(
    scores: torch.Tensor, detections: list[Detection], conf_limit: float
) -> None:
    """Shared detector invariants for one image: CPU scores aligned with unclassified
    Detections, sorted descending, all >= conf_limit, boxes relative with min <= max."""
    assert scores.device.type == "cpu"
    assert scores.ndim == 1
    assert len(scores) == len(detections)
    assert scores.tolist() == sorted(scores.tolist(), reverse=True)
    for score, detection in zip(scores.tolist(), detections):
        assert isinstance(detection, Detection)
        assert detection.confidence == pytest.approx(score)
        assert detection.confidence >= conf_limit
        assert detection.classifications == []
        assert isinstance(detection.bbox, BoundingBox)
        assert 0.0 <= detection.bbox.x_min <= detection.bbox.x_max <= 1.0
        assert 0.0 <= detection.bbox.y_min <= detection.bbox.y_max <= 1.0


def _box_coords(detections: list[Detection]) -> list[float]:
    """Corners of all boxes as one flat list (pytest.approx does not compare nested tuples)."""
    return [
        c
        for d in detections
        for c in (d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max)
    ]


# --------------------------------------------------------------------------- ONNX


@PROPERTY_SETTINGS
@given(conf_limit=st.floats(min_value=0.0, max_value=1.0, width=32))
def test_onnx_classifier_payload_invariants(
    colour_classifier_bundle, colour_images, conf_limit
):
    """A complete, ordered probability vector maps to thresholded taxonomy."""
    model = build_model(
        _onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
    )
    for image in colour_images:
        probs, classifications = model.predict(image)
        assert_classifier_payload(
            probs, classifications, TAXA, conf_limit, sum_atol=1e-5
        )


@pytest.mark.parametrize("conf_limit", [0, 1])
def test_integer_conf_limit_is_accepted(
    colour_classifier_bundle, colour_images, conf_limit
):
    """YAML integer confidence limits at either endpoint are valid."""
    probs, classifications = build_model(
        _onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
    ).predict(colour_images[0])
    assert len(classifications) == int((probs >= conf_limit).sum())


def test_onnx_classifier_accepts_different_source_image_sizes(colour_classifier_bundle):
    """A fixed-shape graph serves different image sizes through its configured resize."""
    model = build_model(_onnx_config(colour_classifier_bundle, "classifier"))
    for size in [(32, 32), (48, 40), (7, 13)]:
        probs, classifications = model.predict(Image.new("RGB", size, (10, 200, 30)))
        assert probs.shape == (len(TAXA),)
        assert classifications[0].species == TAXA[1]["species"]


@PROPERTY_SETTINGS
@given(conf_limit=st.floats(min_value=0.0, max_value=1.0, width=32))
def test_onnx_detector_conf_limit(fixed_detector_bundle, colour_images, conf_limit):
    """Only real rows meeting the confidence limit are kept in descending order."""
    model = build_model(
        _onnx_config(fixed_detector_bundle, "detector", conf_limit=conf_limit)
    )
    scores, detections = model.predict(colour_images[0])
    source_scores = [float(np.float32(score)) for _, _, _, _, score, _ in DETECTOR_ROWS]
    expected = sorted(
        (score for score in source_scores if score and score >= conf_limit),
        reverse=True,
    )
    assert scores.tolist() == pytest.approx(expected)
    assert_detector_payload(scores, detections, conf_limit)


def test_onnx_detector_checks_only_kept_rows(tmp_path, colour_images):
    """A below-threshold row does not validate the coordinates and class it discarded."""
    rows = [[0.1, 0.1, 0.5, 0.5, 0.9, 0.0], [2.0, -1.0, 0.5, 0.5, 0.3, 99.0]]
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=INFO,
        classes=DETECTOR_LABELS,
        output=[rows],
    )
    scores, detections = build_model(
        _onnx_config(bundle, "detector", conf_limit=0.5)
    ).predict(colour_images[0])
    assert scores.tolist() == pytest.approx([0.9])
    assert [d.detected_class for d in detections] == ["animal"]


def test_onnx_detector_number_of_rows_may_vary_between_calls(tmp_path, colour_images):
    """A decoded graph may emit a different K depending on the image supplied."""
    nodes = [
        helper.make_node("GatherND", ["images", "red_pixel"], ["red"]),
        helper.make_node("GreaterOrEqual", ["red", "cutoffs"], ["kept"]),
        helper.make_node("Compress", ["boxes", "kept"], ["output0"], axis=1),
    ]
    initializers = [
        helper.make_tensor("red_pixel", TensorProto.INT64, [1, 4], [0, 0, 0, 0]),
        helper.make_tensor("cutoffs", TensorProto.FLOAT, [2], [0.0, 0.5]),
        helper.make_tensor(
            "boxes", TensorProto.FLOAT, [1, 2, 6], DETECTOR_ROWS[0] + DETECTOR_ROWS[1]
        ),
    ]
    bundle = tiny_models.write_bundle(
        tmp_path / "dynamic",
        role="detector",
        info=INFO,
        classes=DETECTOR_LABELS,
        nodes=nodes,
        initializers=initializers,
        output_shape=[1, None, 6],
    )
    model = build_model(_onnx_config(bundle, "detector"))

    _, red = model.predict(colour_images[0])
    _, blue = model.predict(colour_images[2])

    assert [d.detected_class for d in red] == ["human", "animal"]
    assert [d.detected_class for d in blue] == ["animal"]
    assert _box_coords(red) == pytest.approx(
        DETECTOR_ROWS[1][:4] + DETECTOR_ROWS[0][:4]
    )
    assert _box_coords(blue) == pytest.approx(DETECTOR_ROWS[0][:4])


def test_label_map_renames_mapped_labels_only(fixed_detector_bundle, colour_images):
    """Mapped labels are renamed and unmapped labels stay verbatim."""
    config = _onnx_config(
        fixed_detector_bundle,
        "detector",
        label_map={"animal": "rodent", "vehicle": "car"},
    )
    _, detections = build_model(config).predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["human", "rodent", "car"]


def test_label_map_with_unknown_label_raises(fixed_detector_bundle):
    """A typo that names a label the model cannot emit is rejected."""
    config = _onnx_config(
        fixed_detector_bundle, "detector", label_map={"anmal": "rodent"}
    )
    with pytest.raises(ValueError, match="anmal"):
        build_model(config)


@pytest.mark.parametrize(
    ("label_map", "error"),
    [
        (["animal"], TypeError),
        ({"animal": 1}, TypeError),
        ({1: "animal"}, TypeError),
        ({"animal": ""}, ValueError),
        ({"": "animal"}, ValueError),
    ],
)
def test_invalid_onnx_label_map_raises(fixed_detector_bundle, label_map, error):
    """A label map accepts only non-empty strings as keys and values."""
    with pytest.raises(error):
        build_model(
            _onnx_config(fixed_detector_bundle, "detector", label_map=label_map)
        )


@pytest.mark.parametrize(
    "output",
    [
        [[[0.2], [0.3], [0.5]]],
        [[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
        [[0.5, 0.5]],
        [[0.5, 0.5, 0.5]],
        [[1.5, -0.5, 0.0]],
        [[float("nan"), 0.5, 0.5]],
    ],
    ids=["rank", "batch", "class_count", "not_normalized", "range", "nan"],
)
def test_onnx_classifier_contract_violations_raise(tmp_path, colour_images, output):
    """The classifier refuses invalid tensor shapes and probability vectors."""
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "classifier",
        role="classifier",
        info=INFO,
        classes=TAXA,
        output=output,
    )
    with pytest.raises(ValueError):
        build_model(_onnx_config(bundle, "classifier")).predict(colour_images[0])


def test_onnx_classifier_rolls_up_when_no_class_passes(tmp_path, colour_images):
    """The two Rattus species pass only together, as their genus; the probabilities stay raw."""
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "classifier",
        role="classifier",
        info=INFO,
        classes=TAXA,
        output=[[0.35, 0.35, 0.3]],
    )

    probs, classifications = build_model(
        _onnx_config(bundle, "classifier", conf_limit=0.5)
    ).predict(colour_images[0])

    assert probs.tolist() == pytest.approx([0.35, 0.35, 0.3])
    (rolled_up,) = classifications
    genus = Taxon(**TAXA[0] | {"species": None, "common_name": None})
    assert rolled_up.model_dump(exclude={"confidence"}) == genus.model_dump()
    assert rolled_up.confidence == pytest.approx(0.7)


@pytest.mark.parametrize(
    "output",
    [
        [[0.1, 0.1, 0.5, 0.5, 0.9, 0.0]],
        [[[0.1, 0.1, 0.5, 0.5, 0.9]]],
        [[[0.1, 0.1, 0.5, 0.5, 0.9, 0.0]], [[0.1, 0.1, 0.5, 0.5, 0.9, 0.0]]],
        [[[0.1, 0.1, 0.5, 0.5, 1.5, 0.0]]],
        [[[0.1, 0.1, 0.5, 0.5, float("nan"), 0.0]]],
        [[[0.1, 0.1, 0.5, 0.5, -0.5, 0.0]]],
        [[[0.1, 0.1, 1.5, 0.5, 0.9, 0.0]]],
        [[[0.6, 0.1, 0.5, 0.5, 0.9, 0.0]]],
        [[[0.1, 0.6, 0.5, 0.5, 0.9, 0.0]]],
        [[[0.1, 0.1, 0.5, 0.5, 0.9, 0.5]]],
        [[[0.1, 0.1, 0.5, 0.5, 0.9, -1.0]]],
        [[[0.1, 0.1, 0.5, 0.5, 0.9, 99.0]]],
    ],
    ids=[
        "rank",
        "columns",
        "batch",
        "score_range",
        "score_nan",
        "score_negative",
        "box_range",
        "inverted_x",
        "inverted_y",
        "class_fraction",
        "class_negative",
        "class_too_large",
    ],
)
def test_onnx_detector_contract_violations_raise(tmp_path, colour_images, output):
    """The detector refuses invalid tensor shapes, scores, boxes, and classes."""
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=INFO,
        classes=DETECTOR_LABELS,
        output=output,
    )
    with pytest.raises(ValueError):
        build_model(_onnx_config(bundle, "detector", conf_limit=0.25)).predict(
            colour_images[0]
        )


# --------------------------------------------------------------- shared ONNX models


@pytest.fixture
def onnx_models(colour_classifier_bundle, fixed_detector_bundle):
    """Build both backends to check the shared public prediction contract."""
    return [
        build_model(_onnx_config(colour_classifier_bundle, "classifier")),
        build_model(_onnx_config(fixed_detector_bundle, "detector")),
    ]


# ------------------------------------------------------------------- build_transform


def _random_image(seed: int) -> Image.Image:
    """A reproducible random 24x20 RGB image."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(20, 24, 3), dtype=np.uint8))


@pytest.mark.parametrize("preprocessing", [{}, None])
def test_build_transform_empty_is_identity(preprocessing):
    """An empty node (`{}` or YAML null) leaves the image unchanged."""
    image = _random_image(0)
    result = build_transform(preprocessing)(image)
    assert np.array_equal(np.asarray(result), np.asarray(image))


DETERMINISTIC_TRANSFORMS = [
    (
        "resize",
        {"size": [16, 16], "interpolation": "bilinear", "antialias": True},
        v2.Resize,
    ),
    ("center_crop", {"size": [10, 10]}, v2.CenterCrop),
    ("grayscale", {"num_output_channels": 3}, v2.Grayscale),
    ("random_horizontal_flip", {"p": 1.0}, v2.RandomHorizontalFlip),
    ("pad", {"padding": 2}, v2.Pad),
]


@PROPERTY_SETTINGS
@given(
    order=st.permutations(DETERMINISTIC_TRANSFORMS),
    count=st.integers(min_value=0, max_value=len(DETERMINISTIC_TRANSFORMS)),
    seed=st.integers(min_value=0, max_value=2**16),
)
def test_build_transform_matches_hand_composed_transforms(order, count, seed):
    """Snake_case keys build the same pipeline, in mapping order, as composing the v2
    transforms by hand."""
    chosen = order[:count]
    preprocessing = {name: kwargs for name, kwargs, _ in chosen}
    image = _random_image(seed)

    result = build_transform(preprocessing)(image)

    expected = image
    for _, kwargs, transform_class in chosen:
        expected = transform_class(**kwargs)(expected)
    assert np.array_equal(np.asarray(result), np.asarray(expected))


def test_build_transform_name_matching_ignores_case_and_underscores():
    """`pil_to_tensor` resolves to PILToTensor, CamelCase keys work as well."""
    image = _random_image(1)
    assert isinstance(build_transform({"pil_to_tensor": {}})(image), torch.Tensor)
    flipped = build_transform({"RandomHorizontalFlip": {"p": 1.0}})(image)
    assert np.array_equal(np.asarray(flipped), np.asarray(image)[:, ::-1])


@pytest.mark.parametrize(
    "name", ["no_such_transform", "functional", "query_size", "transform"]
)
def test_build_transform_rejects_unknown_and_non_transform_names(name):
    """Only concrete v2.Transform subclasses resolve; anything else (including the abstract
    base `Transform`) is a ValueError."""
    with pytest.raises(ValueError):
        build_transform({name: {}})


@pytest.mark.parametrize("kwargs", [16, [16, 16], "bilinear"])
def test_build_transform_rejects_non_mapping_kwargs(kwargs):
    """Transform kwargs must be a mapping."""
    with pytest.raises(TypeError):
        build_transform({"resize": kwargs})


@pytest.mark.parametrize("name", [1, None, ("resize",)])
def test_build_transform_rejects_non_string_names(name):
    """Transform names must be strings (e.g. YAML `1: {}` is an error)."""
    with pytest.raises(TypeError):
        build_transform({name: {}})


@pytest.mark.parametrize("preprocessing", [["resize"], "resize", 3])
def test_build_transform_rejects_non_mapping_node(preprocessing):
    """The preprocessing node itself must be a mapping (or empty)."""
    with pytest.raises(TypeError):
        build_transform(preprocessing)


# --------------------------------------------------------- configuration validation


@pytest.mark.parametrize("role", ["classifier", "detector"])
def test_model_info_is_kept(role, colour_classifier_bundle, fixed_detector_bundle):
    """The manifest describes the model that runs in the API response."""
    bundle = colour_classifier_bundle if role == "classifier" else fixed_detector_bundle
    assert build_model(_onnx_config(bundle, role)).meta.info == ModelInfo(**INFO)


@pytest.mark.parametrize("key", ["info", "preprocessing", "classes"])
def test_onnx_model_requires_manifest_keys(mutable_classifier_bundle, key):
    """Required metadata and preprocessing keys cannot be omitted."""
    config = mutable_classifier_bundle / "config.yaml"
    manifest = read_config(config)
    del manifest[key]
    _write_config(config, manifest)
    with pytest.raises(ValueError, match=key):
        build_model(_onnx_config(mutable_classifier_bundle, "classifier"))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("info", {}),
        ("info", {"version": "1"}),
        ("info", "tiny-model"),
        ("info", {"name": "x", "verison": "1"}),
        ("classes", "Rattus"),
        ("classes", {"genus": "Rattus"}),
        ("classes", 3),
        ("classes", []),
        ("classes", [{"genus": ["Rattus"]}]),
        ("classes", [{"genus": "Rattus", "specis": "norvegicus"}]),
    ],
    ids=[
        "empty_info",
        "missing_name",
        "string_info",
        "misspelled_info",
        "string_classes",
        "mapping_classes",
        "scalar_classes",
        "empty_classes",
        "non_string_genus",
        "misspelled_taxon_key",
    ],
)
def test_onnx_model_rejects_malformed_metadata(mutable_classifier_bundle, key, value):
    """Invalid model identity or taxonomy is rejected at build time."""
    path = mutable_classifier_bundle / "config.yaml"
    _write_config(path, read_config(path) | {key: value})
    with pytest.raises((ValueError, TypeError)):
        build_model(_onnx_config(mutable_classifier_bundle, "classifier"))


@pytest.mark.parametrize(
    "classes", [[], ["animal", "animal"], ["animal", ""], ["animal", 1], "animal"]
)
def test_onnx_detector_requires_valid_labels(tmp_path, classes):
    """Detector labels must be distinct, non-empty strings."""
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=INFO,
        classes=classes,
        output=[DETECTOR_ROWS],
    )
    with pytest.raises((ValueError, TypeError)):
        build_model(_onnx_config(bundle, "detector"))


def test_onnx_selector_rejects_a_bundle_for_the_other_role(fixed_detector_bundle):
    """A classifier selector cannot load a detector bundle."""
    with pytest.raises(ValueError, match="(?i)role|classifier|detector"):
        build_model(_onnx_config(fixed_detector_bundle, "classifier"))


@pytest.mark.parametrize(
    "recipe",
    [
        [{"name": "Resize", "args": [[2, 2]]}],
        [{"name": "PILToTensor"}, {"name": "Resize", "args": [[2, 2]]}],
        [
            {"name": "PILToTensor"},
            {"name": "ToDtype", "args": ["float32"], "kwargs": {"scale": True}},
            {"name": "Resize", "args": [[3, 2]]},
        ],
    ],
    ids=["pil_image", "uint8_tensor", "wrong_size"],
)
def test_onnx_model_rejects_preprocessing_outputs_that_do_not_match_the_input(
    mutable_classifier_bundle, colour_images, recipe
):
    """The preprocessed tensor must match the graph input without implicit conversions."""
    path = mutable_classifier_bundle / "config.yaml"
    _write_config(path, read_config(path) | {"preprocessing": recipe})
    with pytest.raises((TypeError, ValueError), match="(?i)tensor|input|shape|dtype"):
        build_model(_onnx_config(mutable_classifier_bundle, "classifier")).predict(
            colour_images[0]
        )


def test_onnx_rejects_an_external_tensor_sidecar(tmp_path):
    """A graph using separate ONNX tensor data is outside the three-file bundle format."""
    bundle = tiny_models.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=INFO,
        classes=DETECTOR_LABELS,
        output=[DETECTOR_ROWS],
    )
    path = bundle / "model.onnx"
    onnx.save_model(
        onnx.load(path),
        path,
        save_as_external_data=True,
        location="tensor.data",
        size_threshold=0,
    )
    assert (bundle / "tensor.data").is_file()
    with pytest.raises(ValueError, match="(?i)external"):
        build_model(_onnx_config(bundle, "detector"))


@pytest.mark.parametrize(
    "content", [b"not an ONNX graph", b"", b'{"weights": [1, 2, 3]}']
)
def test_invalid_onnx_graph_is_a_config_error(mutable_classifier_bundle, content):
    """Invalid model bytes are rejected when the bundle is loaded."""
    (mutable_classifier_bundle / "model.onnx").write_bytes(content)
    with pytest.raises(ValueError):
        build_model(_onnx_config(mutable_classifier_bundle, "classifier"))


def test_missing_local_graph_stays_a_file_not_found_error(mutable_classifier_bundle):
    """A missing local graph is a config error rather than a Hub download error."""
    (mutable_classifier_bundle / "model.onnx").unlink()
    with pytest.raises(FileNotFoundError):
        build_model(_onnx_config(mutable_classifier_bundle, "classifier"))


def test_yolo_classifier_requires_classes(tmp_path):
    """Classes have no default for YOLO classifiers either (checked before any weights)."""
    with pytest.raises(TypeError):
        YoloClassifier.from_config(
            info=INFO,
            model_path=tmp_path / "missing.pt",
            preprocessing={},
            conf_limit=0.1,
        )


@pytest.mark.parametrize("model_class", [YoloClassifier, YoloDetector])
def test_neither_model_path_nor_hf_repo_raises(model_class):
    """Without a default (only SpeciesNet has one), a weights source is required."""
    kwargs = {"info": INFO, "preprocessing": {}, "conf_limit": 0.1}
    if model_class is YoloClassifier:
        kwargs["classes"] = TAXA
    with pytest.raises(ValueError):
        model_class.from_config(**kwargs)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"hf_repo": "org/repository"},
        {"hf_repo": "org/repository", "hf_revision": "main"},
        {
            "hf_repo": "org/repository",
            "hf_revision": "a" * 40,
            "bundle_path": "/tmp/unused",
        },
        {"hf_revision": "a" * 40, "bundle_path": "/tmp/unused"},
    ],
    ids=[
        "neither_source",
        "missing_revision",
        "floating_revision",
        "two_sources",
        "revision_without_repo",
    ],
)
def test_onnx_selector_rejects_invalid_sources(options):
    """A deployment selects exactly one local bundle or pinned Hub revision."""
    with pytest.raises((ValueError, TypeError)):
        build_model({"type": "OnnxClassifier", "conf_limit": 0.1} | options)


@pytest.mark.parametrize("conf_limit", [-0.1, 1.1, float("nan")])
def test_conf_limit_outside_unit_interval_raises(colour_classifier_bundle, conf_limit):
    """Confidence limits must lie in [0, 1]."""
    with pytest.raises(ValueError):
        build_model(
            _onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
        )


@pytest.mark.parametrize("conf_limit", ["0.5", None, True])
def test_non_numeric_conf_limit_raises(colour_classifier_bundle, conf_limit):
    """Strings and bools cannot be used as confidence limits."""
    with pytest.raises(TypeError):
        build_model(
            _onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
        )


# ---------------------------------------------------------------------- config files


def _write_config(path: Path, config) -> Path:
    """Dump a config object to a YAML file."""
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_read_config_returns_the_mapping(colour_classifier_bundle, tmp_path):
    """Read a YAML selector as its original mapping including type."""
    config = _onnx_config(colour_classifier_bundle, "classifier")
    assert read_config(_write_config(tmp_path / "cls.yaml", config)) == config


@pytest.mark.parametrize("content", [["a", "b"], "just a string", 42])
def test_read_config_non_mapping_top_level_raises(tmp_path, content):
    """A config file must contain a mapping at the top level."""
    with pytest.raises(TypeError):
        read_config(_write_config(tmp_path / "cls.yaml", content))


def test_build_model_from_a_mapping(colour_classifier_bundle, colour_images):
    """Build the selected class without changing the caller's mapping."""
    config = _onnx_config(colour_classifier_bundle, "classifier")
    original = dict(config)

    model = build_model(config)

    assert type(model) is OnnxClassifier
    assert config == original
    probs, _ = model.predict(colour_images[0])
    assert probs.shape == (len(TAXA),)


@pytest.mark.parametrize("config", [["type", "OnnxClassifier"], "OnnxClassifier", None])
def test_build_model_non_mapping_raises(config):
    """An in-memory config must be a mapping."""
    with pytest.raises(TypeError):
        build_model(config)


def test_weights_describe_a_local_graph_path(colour_classifier_bundle):
    """A local bundle names its graph file as its weights."""
    model = build_model(_onnx_config(colour_classifier_bundle, "classifier"))
    assert model.meta.weights == str(colour_classifier_bundle / "model.onnx")


@pytest.mark.parametrize(
    ("model_type", "model_class"),
    [
        ("OnnxDetector", OnnxDetector),
        ("SpeciesnetClassifier", SpeciesnetClassifier),
        ("YoloDetector", YoloDetector),
    ],
)
def test_model_class_of_names_the_class_without_building(model_type, model_class):
    """The class a config names is known without loading its model."""
    assert (
        model_class_of({"type": model_type, "model_path": "/nonexistent.pt"})
        is model_class
    )


@pytest.mark.parametrize(
    ("config", "error"),
    [({}, ValueError), ({"type": "ResNet"}, ValueError), ([], TypeError)],
)
def test_model_class_of_rejects_unknown_or_missing_types(config, error):
    """A config without a known type (or no mapping at all) names no class."""
    with pytest.raises(error):
        model_class_of(config)


def test_load_model_matches_keyword_construction(
    colour_classifier_bundle, colour_images, tmp_path
):
    """A file selector and direct construction produce the same predictions on real images."""
    config = _onnx_config(colour_classifier_bundle, "classifier")
    from_file = load_model(_write_config(tmp_path / "cls.yaml", config))
    from_kwargs = OnnxClassifier.from_config(
        bundle_path=colour_classifier_bundle, conf_limit=config["conf_limit"]
    )

    assert type(from_file) is OnnxClassifier
    assert from_file.meta.info == from_kwargs.meta.info
    for image in colour_images:
        probs_file, payload_file = from_file.predict(image)
        probs_kwargs, payload_kwargs = from_kwargs.predict(image)
        assert torch.equal(probs_file, probs_kwargs)
        assert payload_file == payload_kwargs


def test_load_model_builds_an_onnx_detector(
    fixed_detector_bundle, colour_images, tmp_path
):
    """A detector config builds a functional ONNX detector with the supplied label map."""
    config = _onnx_config(
        fixed_detector_bundle, "detector", conf_limit=0.5, label_map={"human": "person"}
    )
    model = load_model(_write_config(tmp_path / "det.yaml", config))
    assert type(model) is OnnxDetector
    _, detections = model.predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["person", "animal"]


def test_load_model_builds_speciesnet(speciesnet_stub, tmp_path):
    """`type: SpeciesnetDetector` builds SpeciesNet, which needs no weights source."""
    config = {
        "type": "SpeciesnetDetector",
        "info": INFO,
        "preprocessing": {},
        "conf_limit": 0.1,
    }
    model = load_model(_write_config(tmp_path / "speciesnet.yaml", config))
    assert type(model) is SpeciesnetDetector
    assert speciesnet_stub.instances[-1].model_name == SPECIESNET_V403B


@pytest.mark.parametrize(
    "model_type", [None, "ResNet", "onnxclassifier", "ModelBase", 3]
)
def test_load_model_unknown_or_missing_type_raises(
    colour_classifier_bundle, tmp_path, model_type
):
    """Type must name one of the model classes exactly."""
    config = _onnx_config(colour_classifier_bundle, "classifier")
    if model_type is None:
        del config["type"]
    else:
        config["type"] = model_type
    with pytest.raises(ValueError):
        load_model(_write_config(tmp_path / "cls.yaml", config))


def test_load_model_missing_required_key_raises(colour_classifier_bundle, tmp_path):
    """A deployment selector must provide a confidence limit."""
    config = _onnx_config(colour_classifier_bundle, "classifier")
    del config["conf_limit"]
    with pytest.raises(TypeError):
        load_model(_write_config(tmp_path / "cls.yaml", config))


@pytest.mark.parametrize(
    "extra", [{"learning_rate": 0.1}, {"batch_size": 4}, {"apply_softmax": True}]
)
def test_load_model_unknown_key_raises(colour_classifier_bundle, tmp_path, extra):
    """Unknown and retired settings are errors."""
    config = _onnx_config(colour_classifier_bundle, "classifier") | extra
    with pytest.raises(TypeError):
        load_model(_write_config(tmp_path / "cls.yaml", config))


# ------------------------------------------------------------------ Hugging Face Hub


@pytest.fixture
def hub_stub(monkeypatch, tmp_path):
    """Record calls to the external Hub file downloader without hitting the network."""
    calls = []

    def fake_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        return str(tmp_path / filename)

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", fake_hf_hub_download)
    return calls


def test_failing_hub_download_raises_weights_download_error(monkeypatch):
    """A failing Hub download surfaces from resolve_weights as WeightsDownloadError (the error
    mapping itself is covered in test_hub.py)."""

    def failing_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", failing_hf_hub_download)
    with pytest.raises(WeightsDownloadError, match="org/rodent-models"):
        resolve_weights(None, "org/rodent-models", "cls.pt", None)


@pytest.mark.parametrize("revision", [None, "v1.2"])
def test_hf_download_uses_configured_repo_file_and_revision(
    hub_stub, tmp_path, revision
):
    """Legacy file downloads forward the configured repository, filename and revision."""
    path = resolve_weights(None, "org/rodent-models", "weights/classifier.pt", revision)
    assert hub_stub == [
        {
            "repo_id": "org/rodent-models",
            "filename": "weights/classifier.pt",
            "revision": revision,
        }
    ]
    assert path == tmp_path / "weights/classifier.pt"


@pytest.mark.parametrize(
    ("local", "repo", "filename", "revision"),
    [
        ("model.pt", "org/repo", "model.pt", None),
        (None, "org/repo", None, None),
        ("model.pt", None, "other.pt", None),
        ("model.pt", None, None, "v1"),
    ],
)
def test_invalid_legacy_weight_sources_fail_before_download(
    hub_stub, local, repo, filename, revision
):
    """Conflicting and incomplete single-file selectors do not contact the Hub."""
    with pytest.raises(ValueError):
        resolve_weights(local, repo, filename, revision)
    assert hub_stub == []


# --------------------------------------------------------- returned tensors (all types)


def _assert_ordinary_tensor(tensor: torch.Tensor) -> None:
    """A returned tensor is a normal CPU tensor that callers may modify in place."""
    assert tensor.device.type == "cpu"
    assert not tensor.is_inference()
    tensor.mul_(1.0)  # raises for inference tensors


def test_onnx_models_return_ordinary_tensors(onnx_models, colour_images):
    """ONNX prediction tensors remain writable CPU tensors."""
    for model in onnx_models:
        _assert_ordinary_tensor(model.predict(colour_images[0])[0])


# ---------------------------------------------------------------------------- YOLO


@pytest.fixture(scope="session")
def yolo_weights(pytestconfig):
    """Return a function giving the path of a pretrained YOLO model in the pytest cache.

    Ultralytics downloads known asset names to the given path on first use, so the
    weights are fetched once and reused across runs. Without network or cache this
    fails loudly instead of skipping, so YOLO coverage cannot silently disappear.
    """
    from ultralytics import YOLO

    cache = getattr(pytestconfig, "cache", None)
    if cache is None:
        pytest.fail(
            "the YOLO tests keep their weights in the pytest cache; do not run with -p no:cacheprovider"
        )
    weights_dir = cache.mkdir("yolo_weights")

    def weights(name: str) -> Path:
        path = weights_dir / name
        try:
            if not path.exists():
                YOLO(str(path))
        except Exception as error:  # noqa: BLE001 - any failure here means the fixture is unusable
            pytest.fail(
                f"pretrained YOLO weights not cached and download failed: {error}"
            )
        return path

    return weights


@pytest.fixture(scope="session")
def ultralytics_images() -> dict[str, Path]:
    """Sample photographs bundled with ultralytics."""
    from ultralytics.utils import ASSETS

    return {"bus": ASSETS / "bus.jpg", "zidane": ASSETS / "zidane.jpg"}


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
    yolo_weights, ultralytics_images
):
    """The pretrained COCO detector: every box of every class is kept and labelled with its
    COCO name, with the same scores as a plain ultralytics call, sorted above conf_limit."""
    weights = yolo_weights("yolo26n.pt")
    model = YoloDetector.from_config(
        info=INFO, model_path=weights, preprocessing={}, conf_limit=0.25
    )
    image = _open_rgb(ultralytics_images["bus"])
    scores, detections = model.predict(image)

    expected = _direct_yolo_detections(weights, image, conf=0.25)
    assert scores.tolist() == pytest.approx([score for score, _ in expected], abs=1e-4)
    # compared as sorted (score, label) pairs, so exactly tied scores cannot flip the order
    returned = sorted((round(d.confidence, 4), d.detected_class) for d in detections)
    assert returned == sorted((round(score, 4), name) for score, name in expected)
    assert {"person", "bus"} <= {d.detected_class for d in detections}
    assert_detector_payload(scores, detections, conf_limit=0.25)
    _assert_ordinary_tensor(scores)


def test_yolo_label_map_renames_coco_labels(yolo_weights, ultralytics_images):
    """label_map renames COCO names: `bus` becomes `vehicle`, other labels stay."""
    model = YoloDetector.from_config(
        info=INFO,
        model_path=yolo_weights("yolo26n.pt"),
        preprocessing={},
        conf_limit=0.25,
        label_map={"bus": "vehicle"},
    )
    _, detections = model.predict(_open_rgb(ultralytics_images["bus"]))
    labels = {d.detected_class for d in detections}
    assert "vehicle" in labels
    assert "bus" not in labels
    assert "person" in labels


def test_yolo_label_map_with_unknown_label_raises(yolo_weights):
    """A label_map key that is no COCO name of the loaded model is rejected after loading."""
    with pytest.raises(ValueError, match="buss"):
        YoloDetector.from_config(
            info=INFO,
            model_path=yolo_weights("yolo26n.pt"),
            preprocessing={},
            conf_limit=0.25,
            label_map={"buss": "vehicle"},
        )


def test_yolo_applies_configured_preprocessing(yolo_weights, ultralytics_images):
    """Configured transforms run before YOLO: a horizontal flip config gives the same
    detections as running ultralytics on the mirrored image."""
    weights = yolo_weights("yolo26n.pt")
    model = YoloDetector.from_config(
        info=INFO,
        model_path=weights,
        preprocessing={"random_horizontal_flip": {"p": 1.0}},
        conf_limit=0.25,
    )
    image = _open_rgb(ultralytics_images["bus"])
    scores, _ = model.predict(image)
    expected = _direct_yolo_detections(weights, ImageOps.mirror(image), conf=0.25)
    assert scores.tolist() == pytest.approx([score for score, _ in expected], abs=1e-4)


def test_yolo_missing_non_asset_path_raises_without_network(tmp_path, monkeypatch):
    """A missing file that is not an ultralytics asset name fails immediately and offline."""
    attempts = []

    def record_connect(self, address):
        attempts.append(address)
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", record_connect)
    with pytest.raises(FileNotFoundError):
        YoloDetector.from_config(
            info=INFO,
            model_path=tmp_path / "rodnet.pt",
            preprocessing={},
            conf_limit=0.25,
        )
    assert attempts == []


def test_yolo_rejects_non_pil_preprocessing_output(yolo_weights, ultralytics_images):
    """YOLO preprocesses internally, so configured transforms must keep PIL images."""
    model = YoloDetector.from_config(
        info=INFO,
        model_path=yolo_weights("yolo26n.pt"),
        preprocessing={"pil_to_tensor": {}},
        conf_limit=0.25,
    )
    with pytest.raises(TypeError):
        model.predict(_open_rgb(ultralytics_images["bus"]))


def test_yolo_classifier_maps_probabilities_to_taxonomy(
    yolo_weights, ultralytics_images
):
    """The pretrained ImageNet classifier: full probability vector plus sorted,
    conf_limit-filtered classifications carrying the configured taxonomy."""
    taxa = placeholder_taxa(1000)  # one entry per ImageNet class
    model = YoloClassifier.from_config(
        info=INFO,
        model_path=yolo_weights("yolo26n-cls.pt"),
        preprocessing={},
        conf_limit=0.05,
        classes=taxa,
    )
    probs, classifications = model.predict(_open_rgb(ultralytics_images["bus"]))

    assert_classifier_payload(
        probs, classifications, taxa, conf_limit=0.05, sum_atol=1e-4
    )
    _assert_ordinary_tensor(probs)


def test_load_model_builds_yolo_models(yolo_weights, tmp_path):
    """`type: YoloDetector` / `type: YoloClassifier` build the YOLO models."""
    detector_config = {
        "type": "YoloDetector",
        "info": INFO,
        "model_path": str(yolo_weights("yolo26n.pt")),
        "preprocessing": {},
        "conf_limit": 0.25,
    }
    classifier_config = {
        "type": "YoloClassifier",
        "info": INFO,
        "model_path": str(yolo_weights("yolo26n-cls.pt")),
        "preprocessing": {},
        "conf_limit": 0.05,
        "classes": placeholder_taxa(1000),
    }
    assert (
        type(load_model(_write_config(tmp_path / "det.yaml", detector_config)))
        is YoloDetector
    )
    assert (
        type(load_model(_write_config(tmp_path / "cls.yaml", classifier_config)))
        is YoloClassifier
    )


def test_building_a_yolo_model_does_not_import_onnxruntime(yolo_weights, tmp_path):
    """ONNX Runtime initializes native code on import, so a deployment without ONNX models must
    not load it (checked in a fresh interpreter, where nothing else has imported it)."""
    script = (
        "import sys\n"
        "from ml_pipeline.models.model import build_model\n"
        "build_model({\n"
        '    "type": "YoloDetector",\n'
        '    "info": {"name": "yolo"},\n'
        '    "model_path": sys.argv[1],\n'
        '    "preprocessing": {},\n'
        '    "conf_limit": 0.25,\n'
        "})\n"
        'assert "onnxruntime" not in sys.modules, "onnxruntime was imported"\n'
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(yolo_weights("yolo26n.pt"))],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_yolo_weights_of_the_wrong_task_raise(yolo_weights):
    """Classifier weights for a detector (and vice versa) are rejected at construction."""
    with pytest.raises(ValueError, match="classify") as wrong_task:
        YoloDetector.from_config(
            info=INFO,
            model_path=yolo_weights("yolo26n-cls.pt"),
            preprocessing={},
            conf_limit=0.25,
        )
    assert "YoloDetector needs 'detect'" in str(wrong_task.value)
    with pytest.raises(ValueError, match="detect") as wrong_task:
        YoloClassifier.from_config(
            info=INFO,
            model_path=yolo_weights("yolo26n.pt"),
            preprocessing={},
            conf_limit=0.05,
            classes=placeholder_taxa(80),
        )
    assert "YoloClassifier needs 'classify'" in str(wrong_task.value)


def test_yolo_classifier_taxonomy_gap_fails_before_loading_weights(tmp_path):
    """A gap in the configured taxonomy is a config error: it is reported before any weights
    are loaded (here the weights file does not exist)."""
    gap = {"class_name": "Mammalia", "order": "Rodentia", "genus": "Rattus"}
    with pytest.raises(ValueError, match=r"\bfamily\b"):
        YoloClassifier.from_config(
            info=INFO,
            model_path=tmp_path / "missing.pt",
            preprocessing={},
            conf_limit=0.05,
            classes=[{"common_name": "blank"}, gap],
        )


def test_yolo_classifier_taxonomy_count_mismatch_raises(yolo_weights):
    """The number of taxonomy entries must equal the model's number of classes."""
    with pytest.raises(ValueError):
        YoloClassifier.from_config(
            info=INFO,
            model_path=yolo_weights("yolo26n-cls.pt"),
            preprocessing={},
            conf_limit=0.05,
            classes=placeholder_taxa(999),
        )


# ------------------------------------------------------------------ SpeciesNet (stub)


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
    scores, result = model.predict(colour_images[0])

    expected = sorted(
        (d for d in detections if d["conf"] >= conf_limit),
        key=lambda d: d["conf"],
        reverse=True,
    )
    assert scores.tolist() == pytest.approx([d["conf"] for d in expected])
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
    monkeypatch.setattr("ml_pipeline.models.model.SpeciesNetDetector", stub)
    return stub


def test_model_without_bundle_gets_a_default_card(speciesnet_stub):
    """Models without a bundle README get a card built from their info and weights."""
    model = SpeciesnetDetector.from_config(info=INFO, preprocessing={}, conf_limit=0.1)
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
    scores, detections = model.predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["human", "animal", "vehicle"]
    assert scores.tolist() == pytest.approx([0.9, 0.8, 0.3])
    _assert_ordinary_tensor(scores)


def test_speciesnet_label_map(colour_images, build_speciesnet_detector):
    """label_map renames SDK labels like any other detector's."""
    model = build_speciesnet_detector(label_map={"human": "person"})
    _, detections = model.predict(colour_images[0])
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


def test_speciesnet_defaults_to_v403b(speciesnet_stub):
    """Without model_path the pinned SpeciesNet v4.0.3b Kaggle model is requested."""
    SpeciesnetDetector.from_config(info=INFO, preprocessing={}, conf_limit=0.1)
    assert speciesnet_stub.instances[-1].model_name == SPECIESNET_V403B


@pytest.mark.parametrize(
    "model_path", ["./models/speciesnet/", "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"]
)
def test_speciesnet_passes_model_path_unchanged(speciesnet_stub, model_path):
    """Local folders and Kaggle ids reach the SDK exactly as configured."""
    SpeciesnetDetector.from_config(
        info=INFO, model_path=model_path, preprocessing={}, conf_limit=0.1
    )
    assert speciesnet_stub.instances[-1].model_name == model_path


def test_speciesnet_runs_on_cpu(speciesnet_stub):
    """The SDK picks its own device (the stub pretends CUDA); the pipeline forces CPU."""
    SpeciesnetDetector.from_config(info=INFO, preprocessing={}, conf_limit=0.1)
    detector = speciesnet_stub.instances[-1]
    assert detector.device == "cpu"
    assert detector.model.moved
    assert all(p.device.type == "cpu" for p in detector.model.parameters())


def test_speciesnet_hub_download_not_implemented(speciesnet_stub, hub_stub):
    """hf_repo/hf_filename fetch one file, but a SpeciesNet model is a folder."""
    with pytest.raises(NotImplementedError):
        SpeciesnetDetector.from_config(
            info=INFO,
            hf_repo="org/speciesnet",
            hf_filename="model.pt",
            preprocessing={},
            conf_limit=0.1,
        )
    assert hub_stub == []


@pytest.mark.parametrize(
    "bad_args",
    [{"preprocessing": {"resize": {"size": [16, 16]}}}, {"conf_limit": 0.005}],
)
def test_speciesnet_invalid_settings_raise(speciesnet_stub, bad_args):
    """SpeciesNet preprocesses itself and has a 0.01 score floor."""
    kwargs = {"info": INFO, "preprocessing": {}, "conf_limit": 0.1} | bad_args
    with pytest.raises(ValueError):
        SpeciesnetDetector.from_config(**kwargs)
    assert speciesnet_stub.instances == []


def test_speciesnet_accepts_its_score_floor(speciesnet_stub):
    """conf_limit 0.01, the SDK's floor itself, is valid."""
    SpeciesnetDetector.from_config(info=INFO, preprocessing={}, conf_limit=0.01)
    assert len(speciesnet_stub.instances) == 1


@pytest.mark.parametrize("preprocessing", [3, ["resize"]])
def test_speciesnet_non_mapping_preprocessing_raises(speciesnet_stub, preprocessing):
    """A preprocessing node that is not a mapping is a TypeError, as for every model."""
    with pytest.raises(TypeError):
        SpeciesnetDetector.from_config(
            info=INFO, preprocessing=preprocessing, conf_limit=0.1
        )
    assert speciesnet_stub.instances == []


@pytest.mark.parametrize("conf_limit", ["0.5", None])
def test_speciesnet_non_numeric_conf_limit_raises(speciesnet_stub, conf_limit):
    """A non-numeric conf_limit gets the explicit TypeError, not a comparison error."""
    with pytest.raises(TypeError, match="conf_limit"):
        SpeciesnetDetector.from_config(
            info=INFO, preprocessing={}, conf_limit=conf_limit
        )


@pytest.mark.parametrize("preprocessing", [{}, None])
def test_speciesnet_accepts_empty_preprocessing(speciesnet_stub, preprocessing):
    """An empty preprocessing node, `{}` or YAML null, is accepted."""
    SpeciesnetDetector.from_config(
        info=INFO, preprocessing=preprocessing, conf_limit=0.1
    )
    assert len(speciesnet_stub.instances) == 1


def test_speciesnet_weights_name_the_default_model(speciesnet_stub):
    """Without model_path, the weights are the pinned default Kaggle model."""
    model = SpeciesnetDetector.from_config(info=INFO, preprocessing={}, conf_limit=0.1)
    assert model.meta.weights == SPECIESNET_V403B


# ------------------------------------------------------- SpeciesNet classifier (stub)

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
    monkeypatch.setattr("ml_pipeline.models.model.SpeciesNetClassifier", stub)
    return stub


def make_speciesnet_classifier(**overrides) -> SpeciesnetClassifier:
    """Load a SpeciesnetClassifier through `from_config` (for tests that patch the SDK class),
    with test defaults, overridable per test."""
    kwargs = {"info": INFO, "preprocessing": {}, "conf_limit": 0.1} | overrides
    return SpeciesnetClassifier.from_config(**kwargs)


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


def test_speciesnet_classifier_returns_probabilities_in_label_order(
    colour_images, build_speciesnet_classifier
):
    """The probability vector follows the label index, not the SDK's score order, also for labels
    that differ only in their uuid; the payload holds the classes >= conf_limit, sorted, with
    their taxonomy."""
    probs, classifications = build_speciesnet_classifier(conf_limit=0.1).predict(
        colour_images[0]
    )

    assert probs.tolist() == pytest.approx(SPECIESNET_SCORES)
    assert [c.confidence for c in classifications] == pytest.approx(
        [0.4, 0.3, 0.15, 0.1]
    )
    assert [c.model_dump(exclude={"confidence"}) for c in classifications] == [
        SPECIESNET_TAXA[1].model_dump(),
        SCIURIDAE.model_dump(),
        SCIURIDAE.model_dump(),
        SPECIESNET_TAXA[4].model_dump(),
    ]
    _assert_ordinary_tensor(probs)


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
    colour_images, case, conf_limit, build_speciesnet_classifier
):
    """For any labels and scores (ties included): the probability vector is the scores in label
    order; if any score passes conf_limit, the classifications are exactly the scores >=
    conf_limit, descending, each with the taxonomy of its own label, otherwise only rolled-up
    entries >= conf_limit. The SDK's softmax scores are taken as given, so the drawn scores need
    not sum to 1."""
    labels, scores = case
    probs, classifications = build_speciesnet_classifier(
        labels=labels, scores=scores, conf_limit=conf_limit
    ).predict(colour_images[0])

    assert probs.tolist() == pytest.approx(scores)
    expected = sorted((score for score in scores if score >= conf_limit), reverse=True)
    if expected:
        assert [c.confidence for c in classifications] == pytest.approx(expected)
        # taxonomy per label (as a multiset: the order between tied scores is open)
        expected_pairs = sorted(
            (label.split(";")[4], score)
            for label, score in zip(labels, scores)
            if score >= conf_limit
        )
        assert sorted(
            (c.genus, c.confidence) for c in classifications
        ) == pytest.approx(expected_pairs)
    else:
        confidences = [c.confidence for c in classifications]
        assert confidences == sorted(confidences, reverse=True)
        assert_rolled_up_passes(classifications, conf_limit)
        assert all(c.species is None and c.common_name is None for c in classifications)


@pytest.mark.parametrize(
    ("conf_limit", "taxon", "confidence"),
    [
        # the two family-level sciuridae classes pass together
        (
            0.42,
            Taxon(class_name="mammalia", order="rodentia", family="sciuridae"),
            0.45,
        ),
        # only with the muridae species, one level further up
        (0.5, Taxon(class_name="mammalia", order="rodentia"), 0.85),
    ],
    ids=["family", "order"],
)
def test_speciesnet_classifier_rolls_up_when_no_class_passes(
    colour_images, conf_limit, taxon, confidence, build_speciesnet_classifier
):
    """No label passes on its own: the label taxonomy is summed upward; the probabilities stay raw."""
    probs, classifications = build_speciesnet_classifier(conf_limit=conf_limit).predict(
        colour_images[0]
    )

    assert probs.tolist() == pytest.approx(SPECIESNET_SCORES)
    (rolled_up,) = classifications
    assert rolled_up.model_dump(exclude={"confidence"}) == taxon.model_dump()
    assert rolled_up.confidence == pytest.approx(confidence)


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
@given(case=weighted_taxa(), data=st.data())
def test_speciesnet_classifier_reports_passing_classes_or_one_higher_level(
    colour_images, case, data, build_speciesnet_classifier
):
    """For any gap-free hierarchy and normalised probabilities: if classes pass conf_limit, they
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
    scores = probability_vector(weights).tolist()
    _, classifications = build_speciesnet_classifier(
        labels=labels, scores=scores, conf_limit=conf_limit
    ).predict(colour_images[0])

    # stable sort: equal probabilities keep class-index order
    passing = sorted(
        (i for i, score in enumerate(scores) if score >= conf_limit),
        key=lambda i: -scores[i],
    )
    if passing:
        assert classifications == [
            Classification(**taxa[i].model_dump(), confidence=scores[i])
            for i in passing
        ]
    else:
        assert_rolled_up_passes(classifications, conf_limit)
        assert len({deepest_rank(c) for c in classifications}) <= 1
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
    speciesnet_classifier_stub,
):
    """The SDK gets device="cpu" and, without model_path, the pinned v4.0.3a crop classifier."""
    model = make_speciesnet_classifier()
    sdk = speciesnet_classifier_stub.instances[-1]
    assert sdk.device == "cpu"
    assert sdk.model_name == SPECIESNET_V403A
    assert model.meta.weights == SPECIESNET_V403A


def test_speciesnet_classifier_passes_model_path_unchanged(speciesnet_classifier_stub):
    """A configured model folder or Kaggle id reaches the SDK as given."""
    model = make_speciesnet_classifier(model_path="./models/speciesnet/")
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
    with pytest.raises(ValueError, match=r"\bfamily\b") as raised:
        build_speciesnet_classifier(
            labels=["u0;;;;;;blank", "u1;mammalia;rodentia;;rattus;;"],
            scores=[0.5, 0.5],
        )
    assert re.search(r"\b1\b", str(raised.value))


def _incomplete_info_json(*args, **kwargs):
    """Stand-in for an SDK constructor reading a local model folder whose info.json lacks a key."""
    raise KeyError("classifier_labels")


@pytest.mark.parametrize(
    ("sdk_class", "make_model"),
    [
        (
            "SpeciesNetDetector",
            lambda: SpeciesnetDetector.from_config(
                info=INFO, preprocessing={}, conf_limit=0.1
            ),
        ),
        ("SpeciesNetClassifier", make_speciesnet_classifier),
    ],
)
def test_speciesnet_with_incomplete_info_json_raises_value_error(
    monkeypatch, sdk_class, make_model
):
    """A SpeciesNet model folder with an incomplete info.json is an invalid config (ValueError)."""
    monkeypatch.setattr(f"ml_pipeline.models.model.{sdk_class}", _incomplete_info_json)
    with pytest.raises(ValueError, match="info.json"):
        make_model()


def test_speciesnet_classifier_rejects_whole_image_models(build_speciesnet_classifier):
    """A `full_image` model (v4.0.3b) expects whole images, not crops: rejected at construction."""
    with pytest.raises(ValueError, match="full_image"):
        build_speciesnet_classifier(model_type="full_image")


def test_speciesnet_classifier_hub_download_not_implemented(
    speciesnet_classifier_stub, hub_stub
):
    """hf_repo/hf_filename fetch one file, but a SpeciesNet model is a folder."""
    with pytest.raises(NotImplementedError):
        make_speciesnet_classifier(hf_repo="org/speciesnet", hf_filename="model.pt")
    assert hub_stub == []


@pytest.mark.parametrize(
    ("bad_args", "error"),
    [
        ({"preprocessing": {"resize": {"size": [16, 16]}}}, ValueError),
        ({"classes": TAXA}, TypeError),
        ({"conf_limit": 1.5}, ValueError),
    ],
)
def test_speciesnet_classifier_invalid_settings_raise(
    speciesnet_classifier_stub, bad_args, error
):
    """SpeciesNet preprocesses itself and brings its own taxonomy; checked before loading."""
    with pytest.raises(error):
        make_speciesnet_classifier(**bad_args)
    assert speciesnet_classifier_stub.instances == []


def test_load_model_builds_the_speciesnet_classifier(
    speciesnet_classifier_stub, tmp_path
):
    """`type: SpeciesnetClassifier` builds the SDK-backed classifier."""
    config = {
        "type": "SpeciesnetClassifier",
        "info": INFO,
        "preprocessing": {},
        "conf_limit": 0.05,
    }
    assert (
        type(load_model(_write_config(tmp_path / "speciesnet_cls.yaml", config)))
        is SpeciesnetClassifier
    )


# -------------------------------------------------------- SpeciesNet (real, opt-in)


@pytest.mark.speciesnet_integration
def test_real_speciesnet_detects_rodent_and_people(ultralytics_images):
    """Real SpeciesNet inference. Run with RUN_SPECIESNET_INTEGRATION=1.

    SPECIESNET_MODEL may name a local model folder or Kaggle id; otherwise the pinned
    default (v4.0.3b) is loaded from the Kaggle cache, downloading it on first use.
    """
    if os.environ.get("RUN_SPECIESNET_INTEGRATION") != "1":
        pytest.skip("Set RUN_SPECIESNET_INTEGRATION=1 to run real SpeciesNet inference")
    model_kwargs = {}
    if "SPECIESNET_MODEL" in os.environ:
        model_kwargs["model_path"] = os.environ["SPECIESNET_MODEL"]

    model = SpeciesnetDetector.from_config(
        info=INFO, preprocessing={}, conf_limit=0.5, **model_kwargs
    )
    _, rodent = model.predict(_open_rgb(Path(__file__).parent / "data" / "rodent.jpg"))
    _, people = model.predict(_open_rgb(ultralytics_images["zidane"]))

    assert "animal" in {d.detected_class for d in rodent}
    labels = {d.detected_class for d in people}
    assert "animal" not in labels
    assert "human" in labels
