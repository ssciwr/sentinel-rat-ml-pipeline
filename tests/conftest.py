"""Fixtures shared by several test files.

Related helpers are grouped into one fixture object each (the classes live in `tests/support/`).
The groups are session scoped, so that Hypothesis `@given` tests may use them.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from hypothesis import strategies as st
from onnx import TensorProto, helper
from PIL import Image, ImageOps
from pydantic import ValidationError

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.model_type import ModelType
from ml_pipeline.core.types import ModelInfo, ModelMeta
from ml_pipeline.registry import ModelRegistry
from ml_pipeline.session.session import ConfigSource, Session
from tests.support.images import ImageFiles
from tests.support.model_kit import ModelKit
from tests.support.onnx_bundles import OnnxBundles
from tests.support.payload_checks import PayloadChecks
from tests.support.taxonomy import TaxonomyKit
from tests.support.tiny_service import TinyService


@pytest.fixture(scope="session")
def make_meta():
    """Factory of test model metadata; session scoped as it is stateless, so `@given` tests may use it."""

    def _make_meta(
        conf_limit: float = 0.1,
        *,
        weights: str = "test-weights",
        card: str = "test card",
    ) -> ModelMeta:
        """Metadata of a test model, with the given confidence limit."""
        return ModelMeta(
            info=ModelInfo(name="tiny-model", version="0", description="test model"),
            conf_limit=conf_limit,
            weights=weights,
            card=card,
        )

    return _make_meta


# ---------------------------------------------------------------------------- taxonomies


@pytest.fixture(scope="session")
def taxonomy() -> TaxonomyKit:
    """Taxonomy strategies and helpers. Session scoped as it is stateless, so `@given` tests may use it."""
    return TaxonomyKit()


# -------------------------------------------------------------------------------- images


@pytest.fixture(scope="session")
def image_files() -> ImageFiles:
    """Writers of test image files. Session scoped as it is stateless, so `@given` tests may use it."""
    return ImageFiles()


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


@pytest.fixture(scope="session")
def open_rgb() -> Callable[[Path], Image.Image]:
    """The opener of image files for the model tests."""

    def open_rgb(path: Path) -> Image.Image:
        """Open an image file as an EXIF-transposed RGB image (the service's job in production).

        Same steps as `ml_pipeline.analysis.images.load_image`, kept here on purpose so the model
        tests do not depend on the service layer.
        """
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    return open_rgb


@pytest.fixture(scope="session")
def ultralytics_images() -> dict[str, Path]:
    """Sample photographs bundled with ultralytics."""
    from ultralytics.utils import ASSETS

    return {"bus": ASSETS / "bus.jpg", "zidane": ASSETS / "zidane.jpg"}


# -------------------------------------------------------------------------- ONNX bundles


@pytest.fixture(scope="session")
def onnx_bundles() -> OnnxBundles:
    """Writers of tiny ONNX bundles. Session scoped as it is stateless, so `@given` tests may use it."""
    return OnnxBundles()


def _red_channel_bundle_fields(role: str) -> dict:
    """The metadata, file name and recipe of the red-channel and decoded-rows test bundles.

    The classifier recipe resizes wider than the graph input and crops the middle, so a test
    can tell the order of the transforms from the probabilities.
    """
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
    return {
        "role": role,
        "info": {
            "name": f"tiny-{role}",
            "version": "1.2",
            "description": f"Test {role}",
        },
        "model_file": "export.onnx",
        "preprocessing": preprocessing,
    }


@pytest.fixture
def classifier_bundle(onnx_bundles, tmp_path: Path) -> Path:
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
    return onnx_bundles.write_bundle(
        tmp_path / "classifier",
        nodes=nodes,
        initializers=initializers,
        output_shape=[1, 2],
        classes=[
            {"genus": "Rattus", "species": "rattus"},
            {"genus": "Mus", "species": "musculus"},
        ],
        **_red_channel_bundle_fields("classifier"),
    )


@pytest.fixture
def detector_bundle(onnx_bundles, tmp_path: Path) -> Path:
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
    return onnx_bundles.write_bundle(
        tmp_path / "detector",
        nodes=nodes,
        initializers=[initializer],
        output_shape=shape,
        classes=["rodent", "person"],
        **_red_channel_bundle_fields("detector"),
    )


@pytest.fixture
def onnx_env_configs(
    onnx_bundles, detector_bundle, classifier_bundle, tmp_path
) -> tuple[Path, Path]:
    """Detector and classifier config files selecting local ONNX bundles."""
    # a session needs a detector that outputs `animal`
    detector = onnx_bundles.deployment(detector_bundle, "detector") | {
        "label_map": {"rodent": "animal"}
    }
    classifier = onnx_bundles.deployment(classifier_bundle, "classifier")
    paths = (tmp_path / "onnx_detector.yaml", tmp_path / "onnx_classifier.yaml")
    for path, values in zip(paths, [detector, classifier]):
        path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return paths


# ------------------------------------------------------------------------ service models


@pytest.fixture(scope="session")
def tiny_service() -> TinyService:
    """The tiny service models and their facts. Session scoped, so `@given` tests may use it."""
    return TinyService()


@pytest.fixture
def tiny_registry(monkeypatch) -> None:
    """Make the tiny test backend (`tests.support.tiny_models`) known to `ModelRegistry`."""
    tiny_types = {
        name: ModelType("tests.support.tiny_models", name, role)
        for name, role in [("TinyDetector", Detector), ("TinyClassifier", Classifier)]
    }
    # a patched copy: the production table itself is never changed
    monkeypatch.setattr(ModelRegistry, "TYPES", {**ModelRegistry.TYPES, **tiny_types})


@pytest.fixture
def service_configs(tiny_registry, tiny_service, tmp_path_factory) -> tuple[Path, Path]:
    """Detector and classifier configs of the tiny service models (see `TinyService`), whose
    types are registered while the test runs."""
    return tiny_service.write_configs(tmp_path_factory.mktemp("service_models"))


@pytest.fixture
def service_session(service_configs) -> Session:
    """A session running the tiny service models, built from their config files."""
    detector_config, classifier_config = service_configs
    return Session.build(
        ConfigSource.from_file(detector_config),
        ConfigSource.from_file(classifier_config),
        ModelRegistry.lookup,
    )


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


@pytest.fixture
def watch_folder(tmp_path) -> Path:
    """An empty directory standing for the watch folder that image paths are relative to."""
    folder = tmp_path / "watch"
    folder.mkdir()
    return folder


@pytest.fixture
def escaping_paths(tmp_path, watch_folder, image_files) -> st.SearchStrategy[str]:
    """A strategy of image paths that must not be read from `watch_folder`.

    Real, readable images sit outside the folder (and one inside, for the absolute path), so
    a skipped path shows the confinement and not a missing file. The paths are absolute,
    climb out with `..` (also after a detour through a subfolder), go through symlinks that
    point outside, or contain a NUL byte.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    image_files.write_two_colour_image(outside / "secret.png")
    image_files.write_two_colour_image(watch_folder / "inside.png")
    (watch_folder / "sub").mkdir()
    (watch_folder / "dir_link").symlink_to(outside, target_is_directory=True)
    (watch_folder / "file_link.png").symlink_to(outside / "secret.png")

    detours = st.integers(min_value=0, max_value=2).map(lambda count: "sub/../" * count)
    return st.one_of(
        st.sampled_from(
            [str(outside / "secret.png"), str(watch_folder / "inside.png")]
        ),
        detours.map(lambda detour: f"{detour}../outside/secret.png"),
        detours.flatmap(
            lambda detour: st.sampled_from(
                [f"{detour}dir_link/secret.png", f"{detour}file_link.png"]
            )
        ),
        st.sampled_from(["inside.png", "sub/../inside.png"]).flatmap(
            lambda name: st.integers(0, len(name)).map(
                lambda index: f"{name[:index]}\x00{name[index:]}"
            )
        ),
    )


# ------------------------------------------------------------------------ model backends


@pytest.fixture(scope="session")
def model_kit() -> ModelKit:
    """Model builders and config files. Session scoped as it is stateless, so `@given` tests may use it."""
    return ModelKit()


@pytest.fixture(scope="session")
def error_fields() -> Callable[[ValidationError], set]:
    """A function giving the fields a validation error points at."""

    def error_fields(error: ValidationError) -> set:
        """The field names (and nested keys) a validation error points at."""
        return {part for detail in error.errors() for part in detail["loc"]}

    return error_fields


@pytest.fixture(scope="session")
def payload_checks() -> PayloadChecks:
    """Assertions on predictions. Session scoped as it is stateless, so `@given` tests may use it."""
    return PayloadChecks()


@pytest.fixture
def hub_stub(monkeypatch, tmp_path):
    """Record calls to the external Hub file downloader without hitting the network."""
    calls = []

    def fake_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        return str(tmp_path / filename)

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", fake_hf_hub_download)
    return calls
