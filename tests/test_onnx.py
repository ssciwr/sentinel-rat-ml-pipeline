"""Tests of the ONNX backend (`ml_pipeline.backends.onnx`) and its versioned bundles.

The models are tiny real graphs in local bundles, written by the `onnx_bundles` fixture
(tests/conftest.py). Models take one in-memory RGB PIL image per `predict` call; loading files
is the service's job.
"""

import shutil
from pathlib import Path

import numpy as np
import onnx
import pytest
from huggingface_hub import constants as hub_constants
from hypothesis import given
from hypothesis import strategies as st
from onnx import TensorProto, helper
from PIL import Image
from pydantic import ValidationError

from ml_pipeline.backends.onnx.models import OnnxClassifier, OnnxDetector
from ml_pipeline.core.config import read_config
from ml_pipeline.core.types import Detection, ModelInfo, Taxon
from ml_pipeline.registry import ModelRegistry
from tests.support.property_settings import PROPERTY_SETTINGS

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


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def rodent_taxa() -> list[dict[str, str]]:
    """Classes of the colour classifier: two species of one genus (red, green) and a mouse."""
    muridae = {
        "kingdom": "Animalia",
        "phylum": "Chordata",
        "class_name": "Mammalia",
        "order": "Rodentia",
        "family": "Muridae",
    }
    return [
        muridae | {"genus": genus, "species": species, "common_name": common_name}
        for genus, species, common_name in [
            ("Rattus", "norvegicus", "brown rat"),
            ("Rattus", "rattus", "black rat"),
            ("Mus", "musculus", "house mouse"),
        ]
    ]


@pytest.fixture(scope="session")
def onnx_config(onnx_bundles):
    """A builder of deployment configs; session scoped, so `@given` tests may use it."""

    def onnx_config(
        bundle: Path, role: str, conf_limit: float = 0.0, **overrides
    ) -> dict:
        """Select a local bundle, by default keeping every score, with optional settings."""
        return onnx_bundles.deployment(bundle, role, conf_limit) | overrides

    return onnx_config


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    """Session-wide directory for tiny model bundles."""
    return tmp_path_factory.mktemp("model_data")


@pytest.fixture(scope="session")
def colour_classifier_bundle(
    data_dir: Path, model_kit, onnx_bundles, rodent_taxa
) -> Path:
    """A tiny ONNX classifier with an RGB-dependent probability vector."""
    return onnx_bundles.write_colour_classifier(
        data_dir / "classifier", info=model_kit.INFO, classes=rodent_taxa
    )


@pytest.fixture
def mutable_classifier_bundle(
    tmp_path: Path, model_kit, onnx_bundles, rodent_taxa
) -> Path:
    """Give each test its own classifier bundle to corrupt or remove files from."""
    return onnx_bundles.write_colour_classifier(
        tmp_path / "classifier", info=model_kit.INFO, classes=rodent_taxa
    )


@pytest.fixture(scope="session")
def fixed_detector_bundle(data_dir: Path, model_kit, onnx_bundles) -> Path:
    """A real ONNX graph returning DETECTOR_ROWS for each image."""
    return onnx_bundles.write_constant_bundle(
        data_dir / "detector",
        role="detector",
        info=model_kit.INFO,
        classes=DETECTOR_LABELS,
        output=[DETECTOR_ROWS],
    )


# ------------------------------------------------------------------------- predictions


def _box_coords(detections: list[Detection]) -> list[float]:
    """Corners of all boxes as one flat list (pytest.approx does not compare nested tuples)."""
    return [
        c
        for d in detections
        for c in (d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max)
    ]


@PROPERTY_SETTINGS
@given(conf_limit=st.floats(min_value=0.0, max_value=1.0, width=32))
def test_onnx_classifier_payload_invariants(
    colour_classifier_bundle,
    colour_images,
    conf_limit,
    model_kit,
    payload_checks,
    onnx_config,
    rodent_taxa,
):
    """The complete, ordered class listing is thresholded, keeping each class's taxonomy."""
    model = model_kit.build(
        onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
    )
    unlimited = model_kit.build(onnx_config(colour_classifier_bundle, "classifier"))
    for image in colour_images:
        payload_checks.classifier_payload(
            model.predict(image),
            unlimited.predict(image),
            rodent_taxa,
            conf_limit,
            sum_atol=1e-5,
        )


@pytest.mark.parametrize("conf_limit", [0, 1])
def test_integer_conf_limit_is_accepted(
    colour_classifier_bundle,
    colour_images,
    conf_limit,
    model_kit,
    onnx_config,
    rodent_taxa,
):
    """YAML integer confidence limits at either endpoint are valid."""
    classifications = model_kit.build(
        onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
    ).predict(colour_images[0])
    everything = model_kit.build(
        onnx_config(colour_classifier_bundle, "classifier")
    ).predict(colour_images[0])
    assert len(everything) == len(rodent_taxa)
    assert len(classifications) == sum(c.confidence >= conf_limit for c in everything)


def test_onnx_classifier_accepts_different_source_image_sizes(
    colour_classifier_bundle, model_kit, onnx_config, rodent_taxa
):
    """A fixed-shape graph serves different image sizes through its configured resize."""
    model = model_kit.build(onnx_config(colour_classifier_bundle, "classifier"))
    for size in [(32, 32), (48, 40), (7, 13)]:
        classifications = model.predict(Image.new("RGB", size, (10, 200, 30)))
        assert len(classifications) == len(rodent_taxa)
        assert classifications[0].species == rodent_taxa[1]["species"]


@PROPERTY_SETTINGS
@given(conf_limit=st.floats(min_value=0.0, max_value=1.0, width=32))
def test_onnx_detector_conf_limit(
    fixed_detector_bundle,
    colour_images,
    conf_limit,
    model_kit,
    payload_checks,
    onnx_config,
):
    """Only real rows meeting the confidence limit are kept in descending order."""
    model = model_kit.build(
        onnx_config(fixed_detector_bundle, "detector", conf_limit=conf_limit)
    )
    detections = model.predict(colour_images[0])
    source_scores = [float(np.float32(score)) for _, _, _, _, score, _ in DETECTOR_ROWS]
    expected = sorted(
        (score for score in source_scores if score and score >= conf_limit),
        reverse=True,
    )
    assert [d.confidence for d in detections] == pytest.approx(expected)
    payload_checks.detector_payload(detections, conf_limit)


def test_onnx_detector_checks_only_kept_rows(
    tmp_path, colour_images, model_kit, onnx_bundles, onnx_config
):
    """A below-threshold row does not validate the coordinates and class it discarded."""
    rows = [[0.1, 0.1, 0.5, 0.5, 0.9, 0.0], [2.0, -1.0, 0.5, 0.5, 0.3, 99.0]]
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=model_kit.INFO,
        classes=DETECTOR_LABELS,
        output=[rows],
    )
    detections = model_kit.build(
        onnx_config(bundle, "detector", conf_limit=0.5)
    ).predict(colour_images[0])
    assert [d.confidence for d in detections] == pytest.approx([0.9])
    assert [d.detected_class for d in detections] == ["animal"]


def test_onnx_detector_number_of_rows_may_vary_between_calls(
    tmp_path, colour_images, model_kit, onnx_bundles, onnx_config
):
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
    bundle = onnx_bundles.write_bundle(
        tmp_path / "dynamic",
        role="detector",
        info=model_kit.INFO,
        classes=DETECTOR_LABELS,
        nodes=nodes,
        initializers=initializers,
        output_shape=[1, None, 6],
    )
    model = model_kit.build(onnx_config(bundle, "detector"))

    red = model.predict(colour_images[0])
    blue = model.predict(colour_images[2])

    assert [d.detected_class for d in red] == ["human", "animal"]
    assert [d.detected_class for d in blue] == ["animal"]
    assert _box_coords(red) == pytest.approx(
        DETECTOR_ROWS[1][:4] + DETECTOR_ROWS[0][:4]
    )
    assert _box_coords(blue) == pytest.approx(DETECTOR_ROWS[0][:4])


def test_label_map_renames_mapped_labels_only(
    fixed_detector_bundle, colour_images, model_kit, onnx_config
):
    """Mapped labels are renamed and unmapped labels stay verbatim."""
    config = onnx_config(
        fixed_detector_bundle,
        "detector",
        label_map={"animal": "rodent", "vehicle": "car"},
    )
    detections = model_kit.build(config).predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["human", "rodent", "car"]


def test_label_map_with_unknown_label_raises(
    fixed_detector_bundle, model_kit, onnx_config
):
    """A typo that names a label the model cannot emit is rejected."""
    config = onnx_config(
        fixed_detector_bundle, "detector", label_map={"anmal": "rodent"}
    )
    with pytest.raises(ValueError, match="anmal"):
        model_kit.build(config)


@pytest.mark.parametrize(
    "label_map",
    [["animal"], {"animal": 1}, {1: "animal"}, {"animal": ""}, {"": "animal"}],
)
def test_invalid_onnx_label_map_raises(
    fixed_detector_bundle, label_map, model_kit, error_fields, onnx_config
):
    """A label map accepts only non-empty strings as keys and values."""
    config = onnx_config(fixed_detector_bundle, "detector", label_map=label_map)
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert "label_map" in error_fields(raised.value)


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
def test_onnx_classifier_contract_violations_raise(
    tmp_path, colour_images, output, model_kit, onnx_bundles, onnx_config, rodent_taxa
):
    """The classifier refuses invalid tensor shapes and probability vectors."""
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "classifier",
        role="classifier",
        info=model_kit.INFO,
        classes=rodent_taxa,
        output=output,
    )
    with pytest.raises(ValueError):
        model_kit.build(onnx_config(bundle, "classifier")).predict(colour_images[0])


def test_onnx_classifier_rolls_up_when_no_class_passes(
    tmp_path, colour_images, model_kit, onnx_bundles, onnx_config, rodent_taxa
):
    """The two Rattus species pass only together, as their genus; at conf_limit 0 the classes
    are listed with their own probabilities."""
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "classifier",
        role="classifier",
        info=model_kit.INFO,
        classes=rodent_taxa,
        output=[[0.35, 0.35, 0.3]],
    )

    classifications = model_kit.build(
        onnx_config(bundle, "classifier", conf_limit=0.5)
    ).predict(colour_images[0])
    everything = model_kit.build(onnx_config(bundle, "classifier")).predict(
        colour_images[0]
    )

    assert [c.confidence for c in everything] == pytest.approx([0.35, 0.35, 0.3])
    assert [c.species for c in everything] == [t["species"] for t in rodent_taxa]
    (rolled_up,) = classifications
    genus = Taxon(**rodent_taxa[0] | {"species": None, "common_name": None})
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
def test_onnx_detector_contract_violations_raise(
    tmp_path, colour_images, output, model_kit, onnx_bundles, onnx_config
):
    """The detector refuses invalid tensor shapes, scores, boxes, and classes."""
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=model_kit.INFO,
        classes=DETECTOR_LABELS,
        output=output,
    )
    with pytest.raises(ValueError):
        model_kit.build(onnx_config(bundle, "detector", conf_limit=0.25)).predict(
            colour_images[0]
        )


# ------------------------------------------------------------ configuration validation


@pytest.mark.parametrize("role", ["classifier", "detector"])
def test_model_info_is_kept(
    role, colour_classifier_bundle, fixed_detector_bundle, model_kit, onnx_config
):
    """The manifest describes the model that runs in the API response."""
    bundle = colour_classifier_bundle if role == "classifier" else fixed_detector_bundle
    assert model_kit.build(onnx_config(bundle, role)).meta.info == ModelInfo(
        **model_kit.INFO
    )


@pytest.mark.parametrize("key", ["info", "preprocessing", "classes"])
def test_onnx_model_requires_manifest_keys(
    mutable_classifier_bundle, key, model_kit, onnx_config
):
    """Required metadata and preprocessing keys cannot be omitted."""
    config = mutable_classifier_bundle / "config.yaml"
    manifest = read_config(config)
    del manifest[key]
    model_kit.write_config(config, manifest)
    with pytest.raises(ValueError, match=key):
        model_kit.build(onnx_config(mutable_classifier_bundle, "classifier"))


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
def test_onnx_model_rejects_malformed_metadata(
    mutable_classifier_bundle, key, value, model_kit, onnx_config
):
    """Invalid model identity or taxonomy is rejected at build time."""
    path = mutable_classifier_bundle / "config.yaml"
    model_kit.write_config(path, read_config(path) | {key: value})
    with pytest.raises((ValueError, TypeError)):
        model_kit.build(onnx_config(mutable_classifier_bundle, "classifier"))


@pytest.mark.parametrize(
    "classes", [[], ["animal", "animal"], ["animal", ""], ["animal", 1], "animal"]
)
def test_onnx_detector_requires_valid_labels(
    tmp_path, classes, model_kit, onnx_bundles, onnx_config
):
    """Detector labels must be distinct, non-empty strings."""
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=model_kit.INFO,
        classes=classes,
        output=[DETECTOR_ROWS],
    )
    with pytest.raises((ValueError, TypeError)):
        model_kit.build(onnx_config(bundle, "detector"))


def test_onnx_selector_rejects_a_bundle_for_the_other_role(
    fixed_detector_bundle, model_kit, onnx_config
):
    """A classifier selector cannot load a detector bundle."""
    with pytest.raises(ValueError, match="(?i)role|classifier|detector"):
        model_kit.build(onnx_config(fixed_detector_bundle, "classifier"))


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
    mutable_classifier_bundle, colour_images, recipe, model_kit, onnx_config
):
    """The preprocessed tensor must match the graph input without implicit conversions."""
    path = mutable_classifier_bundle / "config.yaml"
    model_kit.write_config(path, read_config(path) | {"preprocessing": recipe})
    with pytest.raises((TypeError, ValueError), match="(?i)tensor|input|shape|dtype"):
        model_kit.build(onnx_config(mutable_classifier_bundle, "classifier")).predict(
            colour_images[0]
        )


def test_onnx_rejects_an_external_tensor_sidecar(
    tmp_path, model_kit, onnx_bundles, onnx_config
):
    """A graph using separate ONNX tensor data is outside the three-file bundle format."""
    bundle = onnx_bundles.write_constant_bundle(
        tmp_path / "detector",
        role="detector",
        info=model_kit.INFO,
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
        model_kit.build(onnx_config(bundle, "detector"))


@pytest.mark.parametrize(
    "content", [b"not an ONNX graph", b"", b'{"weights": [1, 2, 3]}']
)
def test_invalid_onnx_graph_is_a_config_error(
    mutable_classifier_bundle, content, model_kit, onnx_config
):
    """Invalid model bytes are rejected when the bundle is loaded."""
    (mutable_classifier_bundle / "model.onnx").write_bytes(content)
    with pytest.raises(ValueError):
        model_kit.build(onnx_config(mutable_classifier_bundle, "classifier"))


def test_missing_local_graph_stays_a_file_not_found_error(
    mutable_classifier_bundle, model_kit, onnx_config
):
    """A missing local graph is a config error rather than a Hub download error."""
    (mutable_classifier_bundle / "model.onnx").unlink()
    with pytest.raises(FileNotFoundError):
        model_kit.build(onnx_config(mutable_classifier_bundle, "classifier"))


@pytest.mark.parametrize("model_type", ["OnnxDetector", "OnnxClassifier"])
@pytest.mark.parametrize(
    "source",
    [
        {"bundle_path": "bundle"},
        {"hf_repo": "org/repository", "hf_revision": "a" * 40},
        {"hf_repo": "org/repository", "hf_revision": "0123456789ABCDEF" * 2 + "0" * 8},
    ],
    ids=["local", "pinned_hub", "uppercase_hash"],
)
def test_onnx_config_accepts_one_bundle_source(hub_stub, model_type, source, model_kit):
    """A local bundle or a pinned Hub revision; parsing loads and downloads nothing."""
    model_kit.parse({"type": model_type, "conf_limit": 0.1} | source)
    assert hub_stub == []


@pytest.mark.parametrize("model_type", ["OnnxDetector", "OnnxClassifier"])
@pytest.mark.parametrize(
    "source",
    [
        {},
        {"hf_repo": "org/repository"},
        {"hf_repo": "", "hf_revision": "a" * 40},
        {"hf_repo": "org/repository", "hf_revision": "main"},
        {"hf_repo": "org/repository", "hf_revision": "a" * 39},
        {"hf_repo": "org/repository", "hf_revision": "a" * 41},
        {"hf_repo": "org/repository", "hf_revision": "g" * 40},
        {"hf_repo": "org/repository", "hf_revision": "a" * 40, "bundle_path": "x"},
        {"hf_revision": "a" * 40, "bundle_path": "x"},
    ],
    ids=[
        "neither_source",
        "missing_revision",
        "empty_repo",
        "floating_revision",
        "short_hash",
        "long_hash",
        "non_hex_hash",
        "two_sources",
        "revision_without_repo",
    ],
)
def test_onnx_config_rejects_invalid_sources(hub_stub, model_type, source, model_kit):
    """A deployment selects exactly one local bundle or pinned Hub revision."""
    with pytest.raises(ValidationError, match="bundle_path|hf_"):
        model_kit.parse({"type": model_type, "conf_limit": 0.1} | source)
    assert hub_stub == []


@pytest.mark.parametrize("conf_limit", [-0.1, 1.1, float("nan"), "0.5", None, True])
def test_invalid_conf_limit_raises(
    colour_classifier_bundle, conf_limit, model_kit, error_fields, onnx_config
):
    """Confidence limits are numbers in [0, 1]; strings and bools are not numbers."""
    config = onnx_config(colour_classifier_bundle, "classifier", conf_limit=conf_limit)
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert "conf_limit" in error_fields(raised.value)


# ------------------------------------------------------------------------ config files


def test_building_a_model_leaves_the_mapping_unchanged(
    colour_classifier_bundle, colour_images, model_kit, onnx_config, rodent_taxa
):
    """Build the selected class without changing the caller's mapping."""
    values = onnx_config(colour_classifier_bundle, "classifier")
    original = dict(values)

    model = model_kit.build(values)

    assert type(model) is OnnxClassifier
    assert values == original
    assert len(model.predict(colour_images[0])) == len(rodent_taxa)


def test_weights_describe_a_local_graph_path(
    colour_classifier_bundle, model_kit, onnx_config
):
    """A local bundle names its graph file as its weights."""
    model = model_kit.build(onnx_config(colour_classifier_bundle, "classifier"))
    assert model.meta.weights == str(colour_classifier_bundle / "model.onnx")


def test_a_config_file_builds_like_the_parsed_config(
    colour_classifier_bundle, colour_images, tmp_path, model_kit, onnx_config
):
    """A file selector and a parsed config object produce the same predictions on real images."""
    config = onnx_config(colour_classifier_bundle, "classifier")
    from_file = model_kit.build_from_file(
        model_kit.write_config(tmp_path / "cls.yaml", config)
    )
    from_parsed = OnnxClassifier.from_config(
        model_kit.parse(config | {"bundle_path": colour_classifier_bundle})
    )

    assert type(from_file) is OnnxClassifier
    assert from_file.meta.info == from_parsed.meta.info
    for image in colour_images:
        # at conf_limit 0 the results hold every class's probability
        assert from_file.predict(image) == from_parsed.predict(image)


def test_a_config_file_builds_an_onnx_detector(
    fixed_detector_bundle, colour_images, tmp_path, model_kit, onnx_config
):
    """A detector config builds a functional ONNX detector with the supplied label map."""
    config = onnx_config(
        fixed_detector_bundle, "detector", conf_limit=0.5, label_map={"human": "person"}
    )
    model = model_kit.build_from_file(
        model_kit.write_config(tmp_path / "det.yaml", config)
    )
    assert type(model) is OnnxDetector
    detections = model.predict(colour_images[0])
    assert [d.detected_class for d in detections] == ["person", "animal"]


# ------------------------------------------------------------------- versioned bundles


@pytest.fixture
def striped_image() -> Image.Image:
    """Four red levels that distinguish a center crop after resizing from a whole-image mean."""
    image = Image.new("RGB", (8, 4))
    for index, red in enumerate((0, 64, 128, 255)):
        image.paste((red, 0, 0), (index * 2, 0, (index + 1) * 2, 4))
    return image


def test_onnx_classifier_uses_recipe_order_and_preserves_exported_probabilities(
    tmp_path: Path,
    classifier_bundle: Path,
    striped_image: Image.Image,
    model_kit,
    onnx_bundles,
) -> None:
    """The configured transform sequence reaches the graph and the scores are used directly."""
    deployment = model_kit.write_config(
        tmp_path / "classifier.yaml",
        onnx_bundles.deployment(classifier_bundle, "classifier"),
    )
    model = model_kit.build_from_file(deployment)

    classifications = model.predict(striped_image)
    everything = model_kit.build(
        onnx_bundles.deployment(classifier_bundle, "classifier", conf_limit=0.0)
    ).predict(striped_image)

    # Nearest resizing yields the four original levels; only the middle two survive the crop.
    assert [c.species for c in everything] == ["musculus", "rattus"]
    assert [c.confidence for c in everything] == pytest.approx([159 / 255, 96 / 255])
    (classification,) = classifications
    assert (classification.genus, classification.species) == ("Mus", "musculus")
    assert classification.confidence == pytest.approx(159 / 255)


def test_onnx_classifier_can_be_built_repeatedly(
    classifier_bundle: Path, striped_image: Image.Image, model_kit, onnx_bundles
) -> None:
    """Repeated model construction produces the same predictions."""
    deployment = onnx_bundles.deployment(classifier_bundle, "classifier", 0.0)

    first = model_kit.build(deployment).predict(striped_image)
    second = model_kit.build(deployment).predict(striped_image)

    assert [c.species for c in first] == [c.species for c in second]
    assert [c.confidence for c in first] == pytest.approx(
        [c.confidence for c in second]
    )


def test_onnx_manifest_accepts_looser_transform_spellings(
    classifier_bundle: Path, striped_image: Image.Image, model_kit, onnx_bundles
) -> None:
    """Transform names in a manifest are matched ignoring case and underscores."""
    onnx_bundles.edit_manifest(
        classifier_bundle,
        preprocessing=[
            {"name": "to_image"},
            {"name": "to_dtype", "args": ["float32"], "kwargs": {"scale": True}},
            {
                "name": "resize",
                "args": [[2, 4]],
                "kwargs": {"interpolation": "nearest", "antialias": False},
            },
            {"name": "CENTERCROP", "kwargs": {"size": [2, 2]}},
        ],
    )

    everything = model_kit.build(
        onnx_bundles.deployment(classifier_bundle, "classifier", conf_limit=0.0)
    ).predict(striped_image)

    # the same values as with the fixture's exactly spelled recipe
    assert [c.species for c in everything] == ["musculus", "rattus"]
    assert [c.confidence for c in everything] == pytest.approx([159 / 255, 96 / 255])


@pytest.mark.parametrize(
    ("conf_limit", "expected_scores", "expected_labels"),
    [
        (0.25, [0.75, 0.25], ["animal", "human"]),
        (0.0, [0.75, 0.25, 0.125], ["animal", "human", "animal"]),
    ],
)
def test_onnx_detector_returns_ranked_labeled_boxes_without_padding(
    detector_bundle: Path,
    striped_image: Image.Image,
    conf_limit: float,
    expected_scores,
    expected_labels,
    model_kit,
    onnx_bundles,
) -> None:
    """A decoded detection at the threshold is retained, but padding never is."""
    config = onnx_bundles.deployment(detector_bundle, "detector", conf_limit) | {
        "label_map": {"rodent": "animal", "person": "human"}
    }
    detections = model_kit.build(config).predict(striped_image)

    assert [detection.confidence for detection in detections] == expected_scores
    assert [detection.detected_class for detection in detections] == expected_labels
    assert detections[0].bbox.model_dump() == {
        "x_min": 0.0,
        "y_min": 0.0,
        "x_max": 0.5,
        "y_max": 1.0,
    }


def test_onnx_classifier_loads_manifest_graph_and_card_from_pinned_hub_snapshot(
    classifier_bundle: Path,
    striped_image: Image.Image,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_kit,
) -> None:
    """A deployment can read a pinned bundle with the real Hub client in offline mode."""
    revision = "a" * 40
    cache = tmp_path / "hub"
    store = cache / "models--test-owner--test-classifier"
    shutil.copytree(classifier_bundle, store / "snapshots" / revision)
    (store / "refs").mkdir()
    (store / "refs" / "main").write_text("b" * 40, encoding="utf-8")
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)

    model = model_kit.build(
        {
            "type": "OnnxClassifier",
            "hf_repo": "test-owner/test-classifier",
            "hf_revision": revision,
            "conf_limit": 0.5,
        }
    )

    assert model.meta.info.name == "tiny-classifier"
    assert model.meta.info.version == "1.2"
    classifications = model.predict(striped_image)
    assert [classification.species for classification in classifications] == [
        "musculus"
    ]


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"preprocessing": [{"name": "collections.Counter"}]}, "transform"),
        ({"opsets": {"ai.onnx": 17}}, "opset"),
        (
            {
                "output": {
                    "name": "output0",
                    "dtype": "float32",
                    "shape": [1, 3],
                    "score_semantics": "probabilities",
                }
            },
            "shape|class count|taxonomy",
        ),
    ],
)
def test_onnx_model_rejects_incompatible_manifest_during_build(
    classifier_bundle: Path, update: dict, message: str, model_kit, onnx_bundles
) -> None:
    """Unsafe or inconsistent model recipes fail before a session can serve them."""
    onnx_bundles.edit_manifest(classifier_bundle, **update)
    with pytest.raises((TypeError, ValueError), match=f"(?i)(?:{message})"):
        model_kit.build(onnx_bundles.deployment(classifier_bundle, "classifier"))


def test_onnx_bundle_requires_the_model_card(
    classifier_bundle: Path, model_kit, onnx_bundles
) -> None:
    """A graph and serving config alone are an incomplete bundle."""
    (classifier_bundle / "README.md").unlink()
    with pytest.raises(
        (FileNotFoundError, ValueError), match=r"(?i)(README\.md|model card)"
    ):
        model_kit.build(onnx_bundles.deployment(classifier_bundle, "classifier"))


@pytest.mark.parametrize(
    "classes",
    [[], ["rodent", "rodent"], ["rodent", ""], ["rodent", 1], "rodent"],
    ids=["empty", "duplicate", "blank", "non_string", "not_a_list"],
)
def test_onnx_detector_manifest_requires_distinct_non_empty_labels(
    detector_bundle: Path, classes, model_kit, onnx_bundles
) -> None:
    """Bad labels are rejected when the manifest is parsed, before the graph (here removed)
    is looked for."""
    onnx_bundles.edit_manifest(detector_bundle, classes=classes)
    (detector_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError, match="classes"):
        model_kit.build(onnx_bundles.deployment(detector_bundle, "detector"))


def test_onnx_classifier_manifest_rejects_a_taxonomy_gap(
    classifier_bundle: Path, model_kit, onnx_bundles
) -> None:
    """A gap in the manifest taxonomy is rejected when the manifest is parsed, before the graph
    (here removed) is looked for. It is the only error reported: the entries are not also
    judged as detector labels."""
    gapped = [{"genus": "Rattus"}, {"class_name": "Mammalia", "genus": "Mus"}]
    onnx_bundles.edit_manifest(classifier_bundle, classes=gapped)
    (classifier_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError) as raised:
        model_kit.build(onnx_bundles.deployment(classifier_bundle, "classifier"))
    (error,) = raised.value.errors()
    assert "class index 1 has a gap: order, family" in error["msg"]


@pytest.mark.parametrize("model_type", ["TorchClassifier", "TorchDetector"])
def test_custom_torch_model_types_are_no_longer_selectable(model_type: str) -> None:
    """Deployment configs cannot choose a removed whole-module pickle backend."""
    with pytest.raises(ValueError, match=model_type):
        ModelRegistry.lookup({"type": model_type})
