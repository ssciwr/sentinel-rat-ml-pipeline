"""Fixtures of the end-to-end tests: the image, containers and the ONNX bundles copied into them."""

from collections.abc import Callable, Iterator
from pathlib import Path

import docker
import pytest

from tests.e2e.service_container import ServiceContainer
from tests.support.onnx_bundles import OnnxBundles


@pytest.fixture(scope="session")
def start_container() -> Iterator[Callable[[], ServiceContainer]]:
    """Starter of containers that see `tests/data` as their watch folder; the image is built
    once per test session, and all containers share one Docker client."""
    ServiceContainer.build_image(Path(__file__).parents[2])
    client = docker.from_env()
    yield lambda: ServiceContainer.start(client, Path(__file__).parents[1] / "data")
    client.close()


@pytest.fixture(scope="session")
def service(start_container) -> Iterator[ServiceContainer]:
    """The container shared by the tests; each test establishes the session it needs."""
    container = start_container()
    yield container
    container.remove()


@pytest.fixture
def fresh_service(start_container) -> Iterator[ServiceContainer]:
    """A container of the test's own, in which nothing has been loaded."""
    container = start_container()
    yield container
    container.remove()


@pytest.fixture
def install_bundles(
    onnx_bundles: OnnxBundles, tmp_path: Path
) -> Callable[[ServiceContainer], dict[str, dict]]:
    """Installer of tiny ONNX bundles with constant outputs into a container's `/models`.

    The bundle folder in the volume is replaced, so leftovers of earlier runs cannot count.
    It returns two session request bodies: `valid`, and `broken`, whose detector bundle's
    manifest declares another opset than its graph has.
    """

    def _install(container: ServiceContainer) -> dict[str, dict]:
        source = tmp_path / "bundles"
        source.mkdir()
        target = "/models/e2e-bundles"
        detector_arguments = {
            "role": "detector",
            "info": {"name": "e2e-detector", "version": "1"},
            "classes": ["animal", "human"],
            # (x1, y1, x2, y2, score, class index); all values are exact in float32
            "output": [
                [
                    [0.125, 0.25, 0.5, 0.75, 0.875, 0],
                    [0.5, 0.125, 0.875, 0.5, 0.75, 1],
                    # below the deployment's conf_limit
                    [0.25, 0.25, 0.75, 0.75, 0.25, 0],
                ]
            ],
        }
        onnx_bundles.write_constant_bundle(source / "detector", **detector_arguments)
        broken = onnx_bundles.write_constant_bundle(
            source / "broken_detector", **detector_arguments
        )
        onnx_bundles.edit_manifest(broken, opsets={"ai.onnx": 17})
        onnx_bundles.write_constant_bundle(
            source / "classifier",
            role="classifier",
            info={"name": "e2e-classifier", "version": "1"},
            classes=[
                {"genus": "Genusred", "species": "red"},
                {"genus": "Genusgreen", "species": "green"},
                {"genus": "Genusblue", "species": "blue"},
            ],
            output=[[0.125, 0.75, 0.125]],
        )
        container.replace_folder(source, target)
        classifier = onnx_bundles.deployment(Path(target) / "classifier", "classifier")
        return {
            body: {
                "detector": onnx_bundles.deployment(Path(target) / folder, "detector"),
                "classifier": classifier,
            }
            for body, folder in (("valid", "detector"), ("broken", "broken_detector"))
        }

    return _install
