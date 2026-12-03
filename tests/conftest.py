"""Fixtures shared by several test files.

Related helpers are grouped into one fixture object each (the classes live in `tests/support/`).
The groups are session scoped, so that Hypothesis `@given` tests may use them.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from ml_pipeline.config import settings
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.model_type import ModelType
from ml_pipeline.core.types import ModelInfo, ModelMeta
from ml_pipeline.registry import ModelRegistry
from tests.support.model_kit import ModelKit

IMAGES = ("hd-zoo-01/a.jpg", "hd-zoo-01/b.jpg")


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


@pytest.fixture
def watch_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A watch folder with the images in IMAGES, used as WATCH_FOLDER_DOCKER."""
    for image in IMAGES:
        path = tmp_path / image
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake jpeg")

    # point WATCH_FOLDER_DOCKER to the temporary watch folder for testing
    monkeypatch.setattr(settings, "WATCH_FOLDER_DOCKER", str(tmp_path))
    return tmp_path


# ------------------------------------------------------------------------ service models


@pytest.fixture
def tiny_registry(monkeypatch) -> None:
    """Make the tiny test backend (`tests.support.tiny_models`) known to `ModelRegistry`."""
    tiny_types = {
        name: ModelType("tests.support.tiny_models", name, role)
        for name, role in [("TinyDetector", Detector), ("TinyClassifier", Classifier)]
    }
    # a patched copy: the production table itself is never changed
    monkeypatch.setattr(ModelRegistry, "TYPES", {**ModelRegistry.TYPES, **tiny_types})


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
