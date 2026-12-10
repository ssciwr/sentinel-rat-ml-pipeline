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
from hypothesis import example, given
from hypothesis import strategies as st
from onnx import TensorProto, helper, numpy_helper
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


# ------------------------------------------------------------- boxes in input pixels


def _write_pixel_detector(
    directory: Path,
    onnx_bundles,
    info: dict[str, str],
    rows: list[list[float]],
    input_size: tuple[int, int] | None,
) -> Path:
    """A detector whose graph returns `rows` with corners in pixels of its input tensor.

    `input_size` is the fixed (height, width) of the input, to which images are resized. With
    None both are dynamic, and images are resized to a shorter edge of 8, keeping the aspect
    ratio, so the tensor differs in size from image to image and from the image itself.
    """
    if input_size is None:
        input_shape = [1, 3, None, None]
        resize = [8]
    else:
        input_shape = [1, 3, *input_size]
        resize = [list(input_size)]
    return onnx_bundles.write_constant_bundle(
        directory,
        role="detector",
        info=info,
        classes=DETECTOR_LABELS,
        output=[rows],
        input_shape=input_shape,
        box_coordinates="input_pixels",
        preprocessing=[
            {"name": "PILToTensor"},
            {"name": "ToDtype", "args": ["float32"], "kwargs": {"scale": True}},
            {"name": "Resize", "args": resize},
        ],
    )


@st.composite
def pixel_boxes(draw, margin: float = 0.0) -> tuple[tuple[int, int], list[float]]:
    """A non-square input (height, width) and ordered xyxy corners in its pixels, reaching up
    to `margin` times the side length beyond each edge."""
    sides = st.integers(min_value=2, max_value=64)
    height, width = draw(
        st.tuples(sides, sides).filter(lambda size: size[0] != size[1])
    )

    def ordered_pair(side: int) -> list[float]:
        corners = st.floats(
            min_value=-margin * side, max_value=(1 + margin) * side, width=32
        )
        return sorted(draw(st.tuples(corners, corners)))

    (x_min, x_max), (y_min, y_max) = ordered_pair(width), ordered_pair(height)
    return (height, width), [x_min, y_min, x_max, y_max]


def _predict_pixel_box(
    tmp_path_factory,
    case: tuple[tuple[int, int], list[float]],
    image: Image.Image,
    model_kit,
    onnx_bundles,
    onnx_config,
) -> list[Detection]:
    """Detections of a pixel detector returning the one box of a `pixel_boxes` case."""
    input_size, corners = case
    bundle = _write_pixel_detector(
        tmp_path_factory.mktemp("pixels") / "detector",
        onnx_bundles,
        model_kit.INFO,
        [[*corners, 0.9, 0.0]],
        input_size,
    )
    return model_kit.build(onnx_config(bundle, "detector")).predict(image)


@PROPERTY_SETTINGS
@given(case=pixel_boxes())
def test_onnx_detector_divides_pixel_boxes_by_the_input_size(
    tmp_path_factory, case, colour_images, model_kit, onnx_bundles, onnx_config
):
    """x is relative to the width and y to the height of the input tensor, not of the image."""
    (height, width), (x_min, y_min, x_max, y_max) = case

    (detection,) = _predict_pixel_box(
        tmp_path_factory, case, colour_images[0], model_kit, onnx_bundles, onnx_config
    )

    assert _box_coords([detection]) == pytest.approx(
        [x_min / width, y_min / height, x_max / width, y_max / height], abs=1e-6
    )


@PROPERTY_SETTINGS
@given(case=pixel_boxes(margin=2.0))
# infinite corners are beyond the edges, too: this box is clipped to the whole input
@example(case=((4, 8), [float("-inf"), 0.0, float("inf"), 4.0]))
def test_onnx_detector_clips_pixel_boxes_to_the_input(
    tmp_path_factory, case, colour_images, model_kit, onnx_bundles, onnx_config
):
    """Corners beyond an edge of the input are moved onto it."""
    (height, width), (x_min, y_min, x_max, y_max) = case

    (detection,) = _predict_pixel_box(
        tmp_path_factory, case, colour_images[0], model_kit, onnx_bundles, onnx_config
    )

    relative = [x_min / width, y_min / height, x_max / width, y_max / height]
    assert _box_coords([detection]) == pytest.approx(
        np.clip(relative, 0.0, 1.0).tolist(), abs=1e-6
    )
    assert all(0.0 <= corner <= 1.0 for corner in _box_coords([detection]))


def test_onnx_detector_scales_pixel_boxes_by_each_input_tensor(
    tmp_path, model_kit, onnx_bundles, onnx_config
):
    """With a dynamic input size every image is scaled by the size of its own tensor."""
    bundle = _write_pixel_detector(
        tmp_path / "detector",
        onnx_bundles,
        model_kit.INFO,
        [[2.0, 2.0, 6.0, 4.0, 0.9, 0.0]],
        input_size=None,
    )
    model = model_kit.build(onnx_config(bundle, "detector"))

    # the tensors are 8 high and 16 wide, and 24 high and 8 wide
    wide = model.predict(Image.new("RGB", (40, 20)))
    tall = model.predict(Image.new("RGB", (10, 30)))

    assert _box_coords(wide) == pytest.approx([2 / 16, 2 / 8, 6 / 16, 4 / 8])
    assert _box_coords(tall) == pytest.approx([2 / 8, 2 / 24, 6 / 8, 4 / 24])


@pytest.mark.parametrize(
    "corners",
    [
        [float("nan"), 1.0, 4.0, 3.0],
        [1.0, 1.0, 4.0, float("nan")],
        [6.0, 1.0, 2.0, 3.0],
        [1.0, 3.0, 4.0, 1.0],
        # clipping would hide the wrong order of these
        [30.0, 1.0, 20.0, 3.0],
        [1.0, -1.0, 4.0, -2.0],
    ],
    ids=[
        "nan_x",
        "nan_y",
        "inverted_x",
        "inverted_y",
        "inverted_x_outside",
        "inverted_y_outside",
    ],
)
def test_onnx_detector_rejects_invalid_pixel_boxes(
    tmp_path, colour_images, corners, model_kit, onnx_bundles, onnx_config
):
    """Clipping does not excuse NaN or reversed corners of a kept row."""
    bundle = _write_pixel_detector(
        tmp_path / "detector",
        onnx_bundles,
        model_kit.INFO,
        [[*corners, 0.9, 0.0]],
        input_size=(4, 8),
    )
    model = model_kit.build(onnx_config(bundle, "detector"))

    with pytest.raises(ValueError, match="(?i)box"):
        model.predict(colour_images[0])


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


# ------------------------------------------------------------------------- graph checks

# input and output shape of the graph written by `_write_zero_detector`
GRAPH_SHAPES = {"input": [1, 3, 2, 2], "output": [1, 2, 6]}


def _write_zero_detector(
    directory: Path,
    onnx_bundles,
    info: dict[str, str],
    output_shape: list[int] = GRAPH_SHAPES["output"],
) -> Path:
    """A valid detector bundle whose graph ignores the image and returns only padding rows."""
    return onnx_bundles.write_constant_bundle(
        directory,
        role="detector",
        info=info,
        classes=DETECTOR_LABELS,
        output=np.zeros(output_shape),
    )


@pytest.fixture
def mutable_detector_bundle(tmp_path: Path, model_kit, onnx_bundles) -> Path:
    """Give each test its own valid detector bundle to break."""
    return _write_zero_detector(tmp_path / "detector", onnx_bundles, model_kit.INFO)


def _use_custom_domain(model: onnx.ModelProto) -> None:
    """Move the graph's operator to a domain outside standard ONNX."""
    model.graph.node[0].domain = "com.example"


def _use_overload(model: onnx.ModelProto) -> None:
    """Select an overload of the graph's operator."""
    model.graph.node[0].overload = "special"


def _hide_custom_operator_in_a_subgraph(model: onnx.ModelProto) -> None:
    """Add a node whose subgraph attribute holds a custom-domain operator."""
    branch = helper.make_graph(
        [helper.make_node("Hidden", [], ["hidden"], domain="com.example")],
        "branch",
        [],
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1])],
    )
    model.graph.node.append(
        helper.make_node(
            "If", ["condition"], ["unused"], then_branch=branch, else_branch=branch
        )
    )


@pytest.mark.parametrize(
    "edit",
    [_use_custom_domain, _use_overload, _hide_custom_operator_in_a_subgraph],
    ids=["custom_domain", "overload", "nested_in_subgraph"],
)
def test_onnx_graph_with_a_non_standard_operator_is_rejected(
    mutable_detector_bundle, edit, model_kit, onnx_bundles, onnx_config
):
    """Only plain standard operators are served, also inside subgraphs."""
    onnx_bundles.edit_graph(mutable_detector_bundle, edit)
    with pytest.raises(ValueError, match="custom ONNX operator"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


def test_onnx_graph_with_model_local_functions_is_rejected(
    mutable_detector_bundle, model_kit, onnx_bundles, onnx_config
):
    """A graph cannot bring its own operator definitions."""
    function = helper.make_function(
        "local",
        "Same",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_opsetid("", 18)],
    )
    onnx_bundles.edit_graph(
        mutable_detector_bundle, lambda model: model.functions.append(function)
    )
    with pytest.raises(ValueError, match="model-local ONNX functions"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


def test_onnx_graph_failing_the_checker_is_an_invalid_graph(
    mutable_detector_bundle, model_kit, onnx_bundles, onnx_config
):
    """A well-formed file describing an inconsistent graph is rejected."""

    def read_an_undefined_value(model: onnx.ModelProto) -> None:
        model.graph.node[0].input[0] = "undefined"

    onnx_bundles.edit_graph(mutable_detector_bundle, read_an_undefined_value)
    with pytest.raises(ValueError, match="invalid ONNX graph"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


def _remove_input(model: onnx.ModelProto) -> None:
    """Leave the graph without an input (the constant graph does not read it)."""
    del model.graph.input[:]


def _add_input(model: onnx.ModelProto) -> None:
    """Declare a second graph input."""
    model.graph.input.append(
        helper.make_tensor_value_info("extra", TensorProto.FLOAT, [1])
    )


def _rename_input(model: onnx.ModelProto) -> None:
    """Name the graph input differently from the manifest."""
    model.graph.input[0].name = "pixels"


def _remove_output(model: onnx.ModelProto) -> None:
    """Leave the graph without an output."""
    del model.graph.output[:]


def _add_output(model: onnx.ModelProto) -> None:
    """Declare a second graph output."""
    model.graph.node.append(helper.make_node("Identity", ["output0"], ["extra"]))
    extra = model.graph.output.add()
    extra.CopyFrom(model.graph.output[0])
    extra.name = "extra"


def _rename_output(model: onnx.ModelProto) -> None:
    """Name the graph output differently from the manifest."""
    model.graph.node[0].output[0] = "scores"
    model.graph.output[0].name = "scores"


@pytest.mark.parametrize(
    ("kind", "edit"),
    [
        ("input", _remove_input),
        ("input", _add_input),
        ("input", _rename_input),
        ("output", _remove_output),
        ("output", _add_output),
        ("output", _rename_output),
    ],
    ids=[
        "no_input",
        "extra_input",
        "renamed_input",
        "no_output",
        "extra_output",
        "renamed_output",
    ],
)
def test_onnx_graph_tensors_must_be_the_ones_named_by_the_manifest(
    mutable_detector_bundle, kind, edit, model_kit, onnx_bundles, onnx_config
):
    """The graph has exactly one input and one output, named as the manifest says."""
    onnx_bundles.edit_graph(mutable_detector_bundle, edit)
    with pytest.raises(ValueError, match=f"must have one {kind} tensor named"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


def _make_input_double(model: onnx.ModelProto) -> None:
    """Declare a float64 graph input."""
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.DOUBLE


def _make_output_double(model: onnx.ModelProto) -> None:
    """Produce and declare a float64 graph output."""
    (constant,) = model.graph.initializer
    values = numpy_helper.to_array(constant).astype(np.float64)
    constant.CopyFrom(numpy_helper.from_array(values, name=constant.name))
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.DOUBLE


@pytest.mark.parametrize(
    ("kind", "edit"),
    [("input", _make_input_double), ("output", _make_output_double)],
    ids=["input", "output"],
)
def test_onnx_graph_tensor_that_is_not_float32_is_rejected(
    mutable_detector_bundle, kind, edit, model_kit, onnx_bundles, onnx_config
):
    """Both graph tensors must have the element type declared by the manifest."""
    onnx_bundles.edit_graph(mutable_detector_bundle, edit)
    with pytest.raises(ValueError, match=f"ONNX {kind} dtype"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


@st.composite
def mismatched_graph_shapes(draw) -> tuple[str, list[int]]:
    """A graph tensor and a shape for it that differs from the manifest in rank (an axis
    dropped or added) or in the size of one dimension."""
    kind = draw(st.sampled_from(sorted(GRAPH_SHAPES)))
    shape = list(GRAPH_SHAPES[kind])
    sizes = st.integers(min_value=1, max_value=8)
    change = draw(st.sampled_from(["drop_axis", "add_axis", "resize_axis"]))
    if change == "drop_axis":
        del shape[draw(st.integers(0, len(shape) - 1))]
    elif change == "add_axis":
        shape.insert(draw(st.integers(0, len(shape))), draw(sizes))
    elif change == "resize_axis":
        axis = draw(st.integers(0, len(shape) - 1))
        shape[axis] = draw(sizes.filter(lambda size: size != shape[axis]))
    return kind, shape


def _declare_input_shape(model: onnx.ModelProto, shape: list[int]) -> None:
    """Replace the declared shape of the graph input."""
    model.graph.input[0].CopyFrom(
        helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)
    )


@PROPERTY_SETTINGS
@given(case=mismatched_graph_shapes())
def test_onnx_graph_shape_differing_from_the_manifest_is_rejected(
    tmp_path_factory, case, model_kit, onnx_bundles, onnx_config
):
    """Rank and fixed dimensions of both graph tensors must be those of the manifest."""
    kind, shape = case
    directory = tmp_path_factory.mktemp("shape") / "detector"
    if kind == "input":
        bundle = _write_zero_detector(directory, onnx_bundles, model_kit.INFO)
        onnx_bundles.edit_graph(
            bundle, lambda model: _declare_input_shape(model, shape)
        )
    elif kind == "output":
        # the constant graph really has this shape; only the manifest keeps the original
        bundle = _write_zero_detector(directory, onnx_bundles, model_kit.INFO, shape)
        manifest = read_config(bundle / "config.yaml")
        onnx_bundles.edit_manifest(
            bundle, output=manifest["output"] | {"shape": GRAPH_SHAPES["output"]}
        )
    with pytest.raises(ValueError, match=f"ONNX {kind} shape"):
        model_kit.build(onnx_config(bundle, "detector"))


def test_onnx_graph_the_runtime_cannot_load_is_a_config_error(
    mutable_detector_bundle, model_kit, onnx_bundles, onnx_config
):
    """A graph passing all checks but refused by ONNX Runtime (here: it adds constants of
    incompatible shapes, which only shape inference notices) is a ValueError."""

    def add_incompatible_constants(model: onnx.ModelProto) -> None:
        model.graph.initializer.append(
            helper.make_tensor("five", TensorProto.FLOAT, [5], [0.0] * 5)
        )
        model.graph.node[0].CopyFrom(
            helper.make_node("Add", ["fixed_output", "five"], ["output0"])
        )

    onnx_bundles.edit_graph(mutable_detector_bundle, add_incompatible_constants)
    with pytest.raises(ValueError, match="ONNX Runtime cannot load"):
        model_kit.build(onnx_config(mutable_detector_bundle, "detector"))


def test_failing_onnx_inference_raises_value_error(
    tmp_path, model_kit, onnx_bundles, onnx_config
):
    """An error inside the graph, for some images only, surfaces as a ValueError."""
    # the sum of the pixels indexes a table of one entry: only a black image stays inside
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
        helper.make_node("Cast", ["total"], ["position"], to=TensorProto.INT64),
        helper.make_node("Unsqueeze", ["position", "first_axis"], ["positions"]),
        helper.make_node("Gather", ["table", "positions"], ["output0"], axis=0),
    ]
    initializers = [
        helper.make_tensor("first_axis", TensorProto.INT64, [1], [0]),
        helper.make_tensor("table", TensorProto.FLOAT, [1, 1, 6], [0.0] * 6),
    ]
    bundle = onnx_bundles.write_bundle(
        tmp_path / "detector",
        role="detector",
        info=model_kit.INFO,
        classes=DETECTOR_LABELS,
        nodes=nodes,
        initializers=initializers,
        output_shape=[1, 1, 6],
    )
    model = model_kit.build(onnx_config(bundle, "detector"))
    assert model.predict(Image.new("RGB", (2, 2), (0, 0, 0))) == []

    with pytest.raises(ValueError, match="ONNX inference failed"):
        model.predict(Image.new("RGB", (2, 2), (255, 255, 255)))


# -------------------------------------------------------------------------- bundle sources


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
    ],
)
def test_onnx_model_rejects_incompatible_manifest_during_build(
    classifier_bundle: Path, update: dict, message: str, model_kit, onnx_bundles
) -> None:
    """Unsafe or inconsistent model recipes fail before a session can serve them."""
    onnx_bundles.edit_manifest(classifier_bundle, **update)
    with pytest.raises((TypeError, ValueError), match=f"(?i)(?:{message})"):
        model_kit.build(onnx_bundles.deployment(classifier_bundle, "classifier"))


@pytest.mark.parametrize("model_type", ["TorchClassifier", "TorchDetector"])
def test_custom_torch_model_types_are_no_longer_selectable(model_type: str) -> None:
    """Deployment configs cannot choose a removed whole-module pickle backend."""
    with pytest.raises(ValueError, match=model_type):
        ModelRegistry.lookup({"type": model_type})
