"""Shared fixtures."""

from pathlib import Path

import pytest

from ml_pipeline.config import settings
from ml_pipeline.core.types import ModelInfo, ModelMeta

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
