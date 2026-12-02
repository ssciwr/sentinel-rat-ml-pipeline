"""Acceptance tests for the custom CPU ONNX model backends and versioned bundles."""

import shutil
from pathlib import Path

import onnx
import pytest
import yaml
from fastapi.testclient import TestClient
from huggingface_hub import constants as hub_constants
from onnx import TensorProto, helper
from PIL import Image
from pydantic import ValidationError

from ml_pipeline.config import Settings
from ml_pipeline.main import create_app
from ml_pipeline.models.model import (
    build_model,
    load_model,
    model_class_of,
    parse_config,
)
from ml_pipeline.session.session import ConfigSource, build_session


def _write_bundle(
    directory: Path,
    role: str,
    nodes: list[onnx.NodeProto],
    initializers: list[TensorProto],
    output_shape: list[int],
    classes: list[dict[str, str]] | list[str],
) -> Path:
    """Write a valid graph, serving manifest, and model card in one directory."""
    directory.mkdir(parents=True)
    input_shape = [1, 3, 2, 2]
    graph = helper.make_graph(
        nodes,
        role,
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, output_shape)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]
    )
    onnx.checker.check_model(model)
    onnx.save_model(model, directory / "export.onnx")

    resize_size = [2, 4] if role == "classifier" else [2, 2]
    preprocessing = [
        {"name": "PILToTensor"},
        {"name": "ToDtype", "args": ["float32"], "kwargs": {"scale": True}},
        {
            "name": "Resize",
            "args": [resize_size],
            "kwargs": {"interpolation": "nearest", "antialias": False},
        },
    ]
    if role == "classifier":
        preprocessing.append({"name": "CenterCrop", "kwargs": {"size": [2, 2]}})

    manifest = {
        "schema_version": 1,
        "role": role,
        "info": {
            "name": f"tiny-{role}",
            "version": "1.2",
            "description": f"Test {role}",
        },
        "model_file": "export.onnx",
        "opsets": {"ai.onnx": 18},
        "input": {"name": "images", "dtype": "float32", "shape": input_shape},
        "output": {
            "name": "output0",
            "dtype": "float32",
            "shape": output_shape,
            "score_semantics": "probabilities",
        },
        "classes": classes,
        "preprocessing": preprocessing,
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (directory / "README.md").write_text(
        f"# Test {role}\n\nVersion 1.2. Generated for inference tests. Out of scope for field use.\n",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def classifier_bundle(tmp_path: Path) -> Path:
    """A classifier emitting two probabilities derived from the red channel."""
    nodes = [
        helper.make_node("Gather", ["images", "red_index"], ["red_channel"], axis=1),
        helper.make_node(
            "ReduceMean", ["red_channel", "spatial_axes"], ["p_red"], keepdims=0
        ),
        helper.make_node("Sub", ["one", "p_red"], ["p_other"]),
        helper.make_node("Concat", ["p_red", "p_other"], ["output0"], axis=1),
    ]
    initializers = [
        helper.make_tensor("red_index", TensorProto.INT64, [1], [0]),
        helper.make_tensor("spatial_axes", TensorProto.INT64, [2], [2, 3]),
        helper.make_tensor("one", TensorProto.FLOAT, [1, 1], [1.0]),
    ]
    return _write_bundle(
        tmp_path / "classifier",
        "classifier",
        nodes,
        initializers,
        [1, 2],
        [
            {"genus": "Rattus", "species": "rattus"},
            {"genus": "Mus", "species": "musculus"},
        ],
    )


@pytest.fixture
def detector_bundle(tmp_path: Path) -> Path:
    """A detector with decoded rows that exercise padding, thresholds, and label mapping."""
    rows = [
        [0.5, 0.0, 1.0, 1.0, 0.25, 1.0],
        [0.0, 0.0, 0.5, 1.0, 0.75, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 0.25, 1.0, 0.125, 0.0],
    ]
    shape = [1, 4, 6]
    initializer = helper.make_tensor(
        "decoded_rows",
        TensorProto.FLOAT,
        shape,
        [value for row in rows for value in row],
    )
    nodes = [helper.make_node("Identity", ["decoded_rows"], ["output0"])]
    return _write_bundle(
        tmp_path / "detector",
        "detector",
        nodes,
        [initializer],
        shape,
        ["rodent", "person"],
    )


@pytest.fixture
def striped_image() -> Image.Image:
    """Four red levels that distinguish a center crop after resizing from a whole-image mean."""
    image = Image.new("RGB", (8, 4))
    for index, red in enumerate((0, 64, 128, 255)):
        image.paste((red, 0, 0), (index * 2, 0, (index + 1) * 2, 4))
    return image


def _deployment(bundle: Path, role: str, conf_limit: float = 0.5) -> dict:
    """Select the ONNX backend and a local bundle directory."""
    return {
        "type": f"Onnx{role.capitalize()}",
        "bundle_path": str(bundle),
        "conf_limit": conf_limit,
    }


def _edit_manifest(bundle: Path, **updates) -> None:
    """Replace fields in a fixture's serving manifest."""
    path = bundle / "config.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(data | updates), encoding="utf-8")


def test_onnx_classifier_uses_recipe_order_and_preserves_exported_probabilities(
    tmp_path: Path, classifier_bundle: Path, striped_image: Image.Image
) -> None:
    """The configured transform sequence reaches the graph and the scores are used directly."""
    deployment = tmp_path / "classifier.yaml"
    deployment.write_text(
        yaml.safe_dump(_deployment(classifier_bundle, "classifier")), encoding="utf-8"
    )
    model = load_model(deployment)

    probabilities, classifications = model.predict(striped_image)

    # Nearest resizing yields the four original levels; only the middle two survive the crop.
    assert probabilities.tolist() == pytest.approx([96 / 255, 159 / 255])
    (classification,) = classifications
    assert (classification.genus, classification.species) == ("Mus", "musculus")
    assert classification.confidence == pytest.approx(159 / 255)


def test_onnx_classifier_can_be_built_repeatedly(
    classifier_bundle: Path, striped_image: Image.Image
) -> None:
    """Repeated model construction produces the same predictions."""
    deployment = _deployment(classifier_bundle, "classifier")

    first, _ = build_model(parse_config(deployment)).predict(striped_image)
    second, _ = build_model(parse_config(deployment)).predict(striped_image)

    assert first.tolist() == pytest.approx(second.tolist())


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
) -> None:
    """A decoded detection at the threshold is retained, but padding never is."""
    config = _deployment(detector_bundle, "detector", conf_limit) | {
        "label_map": {"rodent": "animal", "person": "human"}
    }
    scores, detections = build_model(parse_config(config)).predict(striped_image)

    assert scores.tolist() == expected_scores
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

    model = build_model(
        parse_config(
            {
                "type": "OnnxClassifier",
                "hf_repo": "test-owner/test-classifier",
                "hf_revision": revision,
                "conf_limit": 0.5,
            }
        )
    )

    assert model.meta.info.name == "tiny-classifier"
    assert model.meta.info.version == "1.2"
    _, classifications = model.predict(striped_image)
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
    classifier_bundle: Path, update: dict, message: str
) -> None:
    """Unsafe or inconsistent model recipes fail before a session can serve them."""
    _edit_manifest(classifier_bundle, **update)
    with pytest.raises((TypeError, ValueError), match=f"(?i)(?:{message})"):
        build_model(parse_config(_deployment(classifier_bundle, "classifier")))


def test_onnx_bundle_requires_the_model_card(classifier_bundle: Path) -> None:
    """A graph and serving config alone are an incomplete bundle."""
    (classifier_bundle / "README.md").unlink()
    with pytest.raises(
        (FileNotFoundError, ValueError), match=r"(?i)(README\.md|model card)"
    ):
        build_model(parse_config(_deployment(classifier_bundle, "classifier")))


@pytest.mark.parametrize(
    "classes",
    [[], ["rodent", "rodent"], ["rodent", ""], ["rodent", 1], "rodent"],
    ids=["empty", "duplicate", "blank", "non_string", "not_a_list"],
)
def test_onnx_detector_manifest_requires_distinct_non_empty_labels(
    detector_bundle: Path, classes
) -> None:
    """Bad labels are rejected when the manifest is parsed, before the graph (here removed)
    is looked for."""
    _edit_manifest(detector_bundle, classes=classes)
    (detector_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError, match="classes"):
        build_model(parse_config(_deployment(detector_bundle, "detector")))


def test_onnx_classifier_manifest_rejects_a_taxonomy_gap(
    classifier_bundle: Path,
) -> None:
    """A gap in the manifest taxonomy is rejected when the manifest is parsed, before the graph
    (here removed) is looked for. It is the only error reported: the entries are not also
    judged as detector labels."""
    gapped = [{"genus": "Rattus"}, {"class_name": "Mammalia", "genus": "Mus"}]
    _edit_manifest(classifier_bundle, classes=gapped)
    (classifier_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError) as raised:
        build_model(parse_config(_deployment(classifier_bundle, "classifier")))
    (error,) = raised.value.errors()
    assert "class index 1 has a gap: order, family" in error["msg"]


@pytest.mark.parametrize("model_type", ["TorchClassifier", "TorchDetector"])
def test_custom_torch_model_types_are_no_longer_selectable(model_type: str) -> None:
    """Deployment configs cannot choose a removed whole-module pickle backend."""
    with pytest.raises(ValueError, match=model_type):
        model_class_of({"type": model_type})


def test_invalid_onnx_reload_keeps_the_running_session(
    detector_bundle: Path, classifier_bundle: Path
) -> None:
    """A graph/manifest mismatch is a 422 and the live session still serves its original cards."""
    # a session needs a detector that outputs `animal`
    detector = _deployment(detector_bundle, "detector") | {
        "label_map": {"rodent": "animal", "person": "human"}
    }
    classifier = _deployment(classifier_bundle, "classifier")
    app = create_app(Settings(_env_file=None))
    app.state.session = build_session(
        ConfigSource.from_request(detector), ConfigSource.from_request(classifier)
    )
    client = TestClient(app)
    before = client.get("/api/v1/session")
    assert before.status_code == 200

    _edit_manifest(classifier_bundle, opsets={"ai.onnx": 17})
    failure = client.post(
        "/api/v1/session", json={"detector": detector, "classifier": classifier}
    )

    assert failure.status_code == 422
    assert "opset" in failure.json()["detail"].lower()
    after = client.get("/api/v1/session")
    assert after.status_code == 200
    assert after.json() == before.json()
