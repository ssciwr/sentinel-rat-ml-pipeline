"""Fixtures shared by the service, session and API tests."""

from pathlib import Path

import pytest
from hypothesis import strategies as st

from ml_pipeline.core.types import ModelInfo, ModelMeta
from ml_pipeline.session.session import ConfigSource, Session
from tests.service_support import write_service_configs, write_two_colour_image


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


@pytest.fixture(scope="session")
def service_configs(tmp_path_factory) -> tuple[Path, Path]:
    """Detector and classifier configs of the tiny service models (see tests/service_support.py)."""
    return write_service_configs(tmp_path_factory.mktemp("service_models"))


@pytest.fixture
def service_session(service_configs) -> Session:
    """A session running the tiny service models, built from their config files."""
    detector_config, classifier_config = service_configs
    return Session.build(
        ConfigSource.from_file(detector_config),
        ConfigSource.from_file(classifier_config),
    )


@pytest.fixture
def watch_folder(tmp_path) -> Path:
    """An empty directory standing for the watch folder that image paths are relative to."""
    folder = tmp_path / "watch"
    folder.mkdir()
    return folder


@pytest.fixture
def escaping_paths(tmp_path, watch_folder) -> st.SearchStrategy[str]:
    """A strategy of image paths that must not be read from `watch_folder`.

    Real, readable images sit outside the folder (and one inside, for the absolute path), so
    a skipped path shows the confinement and not a missing file. The paths are absolute,
    climb out with `..` (also after a detour through a subfolder), go through symlinks that
    point outside, or contain a NUL byte.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    write_two_colour_image(outside / "secret.png")
    write_two_colour_image(watch_folder / "inside.png")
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
