"""Tests of the ONNX bundle format: the serving manifest and bundle loading.

The bundles are tiny real graphs written by the `onnx_bundles` fixture (tests/conftest.py).
No model is built from them and no graph is run.
"""

import shutil
from pathlib import Path, PurePosixPath

import pytest
from huggingface_hub import constants as hub_constants
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.backends.onnx.bundle import OnnxBundle
from ml_pipeline.backends.onnx.manifest import Manifest
from ml_pipeline.core.config import read_config
from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.types import ModelInfo, Taxonomy
from tests.support.property_settings import PROPERTY_SETTINGS

BUNDLE_FILES = ["config.yaml", "README.md", "export.onnx"]
HUB_REPO = "test-owner/test-classifier"
HUB_REVISION = "0123456789abcdef" * 2 + "0" * 8

# path segments that are safe in a bundle: no separators, never `.` or `..`
SEGMENTS = st.from_regex(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,8}", fullmatch=True)
FIXTURE_SETTINGS = settings(
    PROPERTY_SETTINGS,
    # the manifest fixtures are only read, so sharing one between examples is fine
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _load(role: str, bundle: Path | str) -> OnnxBundle:
    """Load a bundle from a local directory."""
    return OnnxBundle.load(role, bundle_path=bundle, hf_repo=None, hf_revision=None)


def _load_from_hub(revision: str) -> OnnxBundle:
    """Load the classifier bundle from the test repository at a revision."""
    return OnnxBundle.load(
        "classifier", bundle_path=None, hf_repo=HUB_REPO, hf_revision=revision
    )


@pytest.fixture
def classifier_manifest(classifier_bundle: Path) -> dict:
    """The manifest mapping of the classifier bundle."""
    return read_config(classifier_bundle / "config.yaml")


@pytest.fixture
def detector_manifest(detector_bundle: Path) -> dict:
    """The manifest mapping of the detector bundle."""
    return read_config(detector_bundle / "config.yaml")


@pytest.fixture
def hub_snapshot(
    classifier_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The classifier bundle as a pinned snapshot in the cache of the real Hub client, which
    is offline. `main` points elsewhere, so only the pinned revision finds the files."""
    cache = tmp_path / "hub"
    store = cache / f"models--{HUB_REPO.replace('/', '--')}"
    snapshot = store / "snapshots" / HUB_REVISION
    shutil.copytree(classifier_bundle, snapshot)
    (store / "refs").mkdir()
    (store / "refs" / "main").write_text("b" * 40, encoding="utf-8")
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    return snapshot


# ---------------------------------------------------------------------- loading a bundle


@pytest.mark.parametrize("as_type", [Path, str])
def test_local_bundle_gives_manifest_graph_weights_and_card(
    classifier_bundle: Path, as_type
):
    """A local bundle names its graph file as its weights and its README.md as its card."""
    bundle = _load("classifier", as_type(classifier_bundle))

    assert isinstance(bundle.manifest.info, ModelInfo)
    assert bundle.manifest.info.model_dump() == {
        "name": "tiny-classifier",
        "version": "1.2",
        "description": "Test classifier",
    }
    assert bundle.graph_path == classifier_bundle.resolve() / "export.onnx"
    assert bundle.weights == str(classifier_bundle / "export.onnx")
    assert bundle.card == "# Fixture model\n\nIntended for tests only.\n"


def test_classifier_bundle_classes_are_a_taxonomy(classifier_bundle: Path):
    """Classifier classes keep their taxonomy in output order."""
    classes = _load("classifier", classifier_bundle).manifest.classes

    assert isinstance(classes, Taxonomy)
    assert [(taxon.genus, taxon.species) for taxon in classes.root] == [
        ("Rattus", "rattus"),
        ("Mus", "musculus"),
    ]


def test_detector_bundle_classes_are_labels(detector_bundle: Path):
    """Detector classes are the labels in class index order."""
    assert _load("detector", detector_bundle).manifest.classes == ["rodent", "person"]


@pytest.mark.parametrize(
    ("role", "other"), [("classifier", "detector"), ("detector", "classifier")]
)
def test_bundle_of_the_other_role_is_rejected(role, other, request):
    """A deployment of one role cannot load a bundle of the other."""
    bundle = request.getfixturevalue(f"{other}_bundle")
    with pytest.raises(ValueError, match=f"needs a {role} bundle, got {other}"):
        _load(role, bundle)


@pytest.mark.parametrize("filename", BUNDLE_FILES)
def test_missing_local_file_stays_a_file_not_found_error(
    classifier_bundle: Path, filename
):
    """Manifest, model card and graph are required; a missing local one is a config error
    rather than a Hub download error."""
    (classifier_bundle / filename).unlink()
    with pytest.raises(FileNotFoundError, match=filename):
        _load("classifier", classifier_bundle)


@pytest.mark.parametrize("filename", BUNDLE_FILES)
def test_local_file_resolving_outside_the_bundle_is_rejected(
    classifier_bundle: Path, tmp_path: Path, filename
):
    """A symlink must not lead a bundle file out of the bundle directory."""
    outside = tmp_path / f"outside-{filename}"
    (classifier_bundle / filename).rename(outside)
    (classifier_bundle / filename).symlink_to(outside)
    with pytest.raises(ValueError, match="resolves outside"):
        _load("classifier", classifier_bundle)


def test_invalid_yaml_manifest_is_a_value_error(classifier_bundle: Path):
    """A manifest that is no YAML is reported like any other invalid manifest."""
    (classifier_bundle / "config.yaml").write_text("role: [", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid ONNX bundle config.yaml"):
        _load("classifier", classifier_bundle)


@pytest.mark.parametrize("revision", [HUB_REVISION, HUB_REVISION.upper()])
def test_bundle_loads_from_a_pinned_hub_snapshot(hub_snapshot: Path, revision):
    """All files come from the pinned commit; its hash is reported in one spelling."""
    bundle = _load_from_hub(revision)

    assert bundle.manifest.info.name == "tiny-classifier"
    assert bundle.graph_path == hub_snapshot / "export.onnx"
    assert bundle.weights == f"hf:{HUB_REPO}/export.onnx@{HUB_REVISION}"
    assert bundle.card == (hub_snapshot / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("filename", BUNDLE_FILES)
def test_unavailable_hub_file_is_a_download_error(hub_snapshot: Path, filename):
    """A bundle file the Hub cannot provide is a download failure, not a config error."""
    (hub_snapshot / filename).unlink()
    with pytest.raises(WeightsDownloadError, match=filename):
        _load_from_hub(HUB_REVISION)


# ------------------------------------------------------------------- manifest validation


@pytest.mark.parametrize("key", ["info", "preprocessing", "classes"])
def test_bundle_requires_manifest_keys(
    classifier_bundle: Path, classifier_manifest: dict, key, model_kit
):
    """Required metadata and preprocessing keys cannot be omitted."""
    del classifier_manifest[key]
    model_kit.write_config(classifier_bundle / "config.yaml", classifier_manifest)
    with pytest.raises(ValidationError, match=key):
        _load("classifier", classifier_bundle)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("info", {}),
        ("info", {"version": "1"}),
        ("info", "tiny-model"),
        ("info", {"name": "x", "verison": "1"}),
        ("info", {"name": "x", "version": 1}),
        ("info", {"name": "", "version": "1"}),
        ("classes", "Rattus"),
        ("classes", {"genus": "Rattus"}),
        ("classes", 3),
        ("classes", []),
        ("classes", [{"genus": ["Rattus"]}]),
        ("classes", [{"genus": "Rattus", "specis": "norvegicus"}]),
        ("schema_version", 0),
        ("schema_version", 2),
        ("schema_version", True),
        ("schema_version", 1.0),
        ("role", "segmenter"),
        ("opsets", {}),
        ("opsets", {"ai.onnx": 0}),
        ("opsets", {"ai.onnx.ml": 3}),
        ("preprocessing", []),
        ("preprocessing", [{"args": []}]),
        ("preprocessing", [{"name": "Resize", "arguments": []}]),
        ("calibration", {}),
    ],
)
def test_manifest_rejects_malformed_values(classifier_manifest: dict, key, value):
    """The manifest is validated strictly, and the error names the offending key."""
    with pytest.raises(ValidationError, match=key):
        Manifest.model_validate(classifier_manifest | {key: value})


@pytest.mark.parametrize(
    ("tensor", "update"),
    [
        ("input", {"name": ""}),
        ("input", {"dtype": "uint8"}),
        ("input", {"layout": "NCHW"}),
        ("output", {"dtype": "float16"}),
        ("output", {"score_semantics": "logits"}),
    ],
)
def test_manifest_rejects_unsupported_tensor_specs(
    classifier_manifest: dict, tensor, update
):
    """Only named float32 tensors with probability outputs are part of version 1."""
    manifest = classifier_manifest | {tensor: classifier_manifest[tensor] | update}
    with pytest.raises(ValidationError, match=tensor):
        Manifest.model_validate(manifest)


def test_detector_manifest_requires_box_coordinates(detector_manifest: dict):
    """A detector must say in which units its box corners are; there is no default."""
    spec = dict(detector_manifest["output"])
    del spec["box_coordinates"]
    with pytest.raises(ValidationError, match="box_coordinates"):
        Manifest.model_validate(detector_manifest | {"output": spec})


@pytest.mark.parametrize("value", ["pixels", "absolute", "Relative", "", None, 1])
def test_detector_manifest_rejects_unknown_box_coordinates(
    detector_manifest: dict, value
):
    """Only the known units are accepted."""
    # the unchanged manifest is valid, so the rejection below is due to the value alone
    assert Manifest.model_validate(detector_manifest)
    spec = detector_manifest["output"] | {"box_coordinates": value}
    with pytest.raises(ValidationError, match="box_coordinates"):
        Manifest.model_validate(detector_manifest | {"output": spec})


@pytest.mark.parametrize("value", ["relative", "input_pixels"])
def test_classifier_manifest_rejects_box_coordinates(classifier_manifest: dict, value):
    """A classifier has no boxes, so it cannot declare their units."""
    spec = classifier_manifest["output"] | {"box_coordinates": value}
    with pytest.raises(ValidationError, match="box_coordinates"):
        Manifest.model_validate(classifier_manifest | {"output": spec})


@pytest.mark.parametrize("shape", [[1, 3, 2, 2], [None, 3, None, None]])
def test_manifest_accepts_fixed_and_dynamic_image_shapes(
    classifier_manifest: dict, shape
):
    """The batch, height and width of the input may be dynamic."""
    spec = classifier_manifest["input"] | {"shape": shape}
    assert Manifest.model_validate(classifier_manifest | {"input": spec})


@pytest.mark.parametrize(
    "shape",
    [
        [3, 2, 2],
        [2, 3, 2, 2],
        [1, 1, 2, 2],
        [1, None, 2, 2],
        [1, 3, 0, 2],
        [1, 3, 2, 0],
        [1, 3, -1, 2],
    ],
)
def test_manifest_rejects_input_shapes_that_are_no_rgb_image(
    classifier_manifest: dict, shape
):
    """The input is one RGB image with a leading batch axis."""
    spec = classifier_manifest["input"] | {"shape": shape}
    # a negative size is refused by the field type, which names the path `input.shape`
    with pytest.raises(ValidationError, match=r"input[ .]shape"):
        Manifest.model_validate(classifier_manifest | {"input": spec})


@pytest.mark.parametrize(
    ("role", "shape"), [("classifier", [None, 2]), ("detector", [None, None, 6])]
)
def test_manifest_accepts_dynamic_output_dimensions(role, shape, request):
    """The batch of either output and the row count of a detector may be dynamic."""
    manifest = request.getfixturevalue(f"{role}_manifest")
    spec = manifest["output"] | {"shape": shape}
    assert Manifest.model_validate(manifest | {"output": spec})


@pytest.mark.parametrize(
    ("role", "shape"),
    [
        ("classifier", [2]),
        ("classifier", [2, 2]),
        ("classifier", [1, 3]),
        ("classifier", [1, None]),
        ("detector", [4, 6]),
        ("detector", [2, 4, 6]),
        ("detector", [1, 4, 5]),
        ("detector", [1, 4, None]),
    ],
)
def test_manifest_rejects_output_shapes_that_do_not_fit_the_role(role, shape, request):
    """A classifier emits one probability per class, a detector rows of six values."""
    manifest = request.getfixturevalue(f"{role}_manifest")
    spec = manifest["output"] | {"shape": shape}
    with pytest.raises(ValidationError, match=f"{role} output shape"):
        Manifest.model_validate(manifest | {"output": spec})


@pytest.mark.parametrize(
    ("role", "classes", "message"),
    [
        ("classifier", ["rodent", "person"], "classifier classes must be taxonomy"),
        ("detector", [{"genus": "Mus"}], "detector classes must be label strings"),
    ],
)
def test_manifest_rejects_classes_of_the_other_role(role, classes, message, request):
    """Classifiers list taxa and detectors list labels."""
    manifest = request.getfixturevalue(f"{role}_manifest")
    with pytest.raises(ValidationError, match=message):
        Manifest.model_validate(manifest | {"classes": classes})


@pytest.mark.parametrize(
    "classes",
    [[], ["rodent", "rodent"], ["rodent", ""], ["rodent", 1], "rodent"],
    ids=["empty", "duplicate", "blank", "non_string", "not_a_list"],
)
def test_detector_manifest_requires_distinct_non_empty_labels(
    detector_bundle: Path, classes, onnx_bundles
):
    """Bad labels are rejected when the manifest is parsed, before the graph (here removed)
    is looked for."""
    onnx_bundles.edit_manifest(detector_bundle, classes=classes)
    (detector_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError, match="classes"):
        _load("detector", detector_bundle)


def test_classifier_manifest_rejects_a_taxonomy_gap(
    classifier_bundle: Path, onnx_bundles
):
    """A gap in the manifest taxonomy is rejected when the manifest is parsed, before the graph
    (here removed) is looked for. It is the only error reported: the entries are not also
    judged as detector labels."""
    gapped = [{"genus": "Rattus"}, {"class_name": "Mammalia", "genus": "Mus"}]
    onnx_bundles.edit_manifest(classifier_bundle, classes=gapped)
    (classifier_bundle / "export.onnx").unlink()
    with pytest.raises(ValidationError) as raised:
        _load("classifier", classifier_bundle)
    (error,) = raised.value.errors()
    assert "class index 1 has a gap: order, family" in error["msg"]


@FIXTURE_SETTINGS
@given(folders=st.lists(SEGMENTS, max_size=3), stem=SEGMENTS)
def test_manifest_accepts_relative_graph_paths(
    classifier_manifest: dict, folders, stem
):
    """Any normalized relative path to an .onnx file may name the graph."""
    model_file = str(PurePosixPath(*folders, f"{stem}.onnx"))
    manifest = Manifest.model_validate(classifier_manifest | {"model_file": model_file})
    assert manifest.model_file == model_file


@FIXTURE_SETTINGS
@given(
    segments=st.lists(SEGMENTS, max_size=3),
    data=st.data(),
    intruder=st.sampled_from(["..", ".", "", "a\\b", "a\x00b"]),
)
def test_manifest_rejects_graph_paths_with_unsafe_parts(
    classifier_manifest: dict, segments, data, intruder
):
    """Climbing, unnormalized, backslash and NUL parts are refused anywhere in the path;
    a leading empty part makes the path absolute."""
    index = data.draw(st.integers(0, len(segments)))
    parts = [*segments[:index], intruder, *segments[index:], "model.onnx"]
    with pytest.raises(ValidationError, match="model_file"):
        Manifest.model_validate(classifier_manifest | {"model_file": "/".join(parts)})


@pytest.mark.parametrize("model_file", ["", "model", "model.bin", "model.onnx.txt"])
def test_manifest_requires_an_onnx_graph_file(classifier_manifest: dict, model_file):
    """The graph is a file with the .onnx suffix."""
    with pytest.raises(ValidationError, match="model_file"):
        Manifest.model_validate(classifier_manifest | {"model_file": model_file})
