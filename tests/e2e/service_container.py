"""The service's Docker image and the containers the end-to-end tests run from it."""

import io
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Self

import httpx2
import pytest
from docker import DockerClient
from docker.models.containers import Container


class ServiceContainer:
    """One running container of the service's image, started with the baseline configs.

    Every container shares the named volume `VOLUME` at `/models`, so models are downloaded
    only once. Build one with `start` after `build_image`.

    Args:
        container: A started container.
    """

    IMAGE = "sentinel-rat-ml-pipeline:e2e"
    VOLUME = "sentinel-rat-e2e-models"
    DETECTOR_CONFIG = "configs/speciesnet_detector.yaml"
    CLASSIFIER_CONFIG = "configs/speciesnet_classifier.yaml"
    STARTUP_SECONDS = 120
    # the first session build downloads about 1 GB
    REQUEST_SECONDS = 1800

    def __init__(self, container: Container):
        self.container = container

    @classmethod
    def build_image(cls, context: Path) -> None:
        """Build the service's image; a failing build fails the test.

        Args:
            context: The repository root, holding the Dockerfile.
        """
        # The one step done with the `docker` command line instead of the Docker SDK: the SDK
        # has no BuildKit support (docker/docker-py issue #2230, open since 2019), so
        # `client.images.build` would use Docker's deprecated classic builder, with its own
        # layer cache (full rebuild, extra untagged layers on disk), and would break on
        # BuildKit-only Dockerfile syntax. The command line builds the image as developers do.
        completed = subprocess.run(
            ["docker", "build", "-t", cls.IMAGE, str(context)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            pytest.fail(
                f"docker build exited with {completed.returncode}:\n"
                f"{completed.stdout[-5000:]}\n{completed.stderr[-5000:]}"
            )

    @classmethod
    def start(cls, client: DockerClient, images: Path) -> Self:
        """Start a container and wait until it answers `/health`.

        Args:
            client: Client of the Docker daemon.
            images: Host folder mounted read-only as the watch folder.

        Returns:
            The running container, in which nothing has been loaded yet.
        """
        container = cls(
            client.containers.run(
                cls.IMAGE,
                detach=True,
                # Docker picks a free host port
                ports={"8000/tcp": ("127.0.0.1", None)},
                environment={
                    "DETECTOR_CONFIG": cls.DETECTOR_CONFIG,
                    "CLASSIFIER_CONFIG": cls.CLASSIFIER_CONFIG,
                },
                volumes={
                    cls.VOLUME: {"bind": "/models", "mode": "rw"},
                    str(images): {"bind": "/data/images", "mode": "ro"},
                },
            )
        )
        try:
            container._wait_until_healthy()
        except BaseException:
            # nobody else holds the container yet, so it would be left running
            container.remove()
            raise
        return container

    def restart(self) -> None:
        """Restart the container and wait until it answers `/health` again."""
        self.container.restart()
        self._wait_until_healthy()

    def remove(self) -> None:
        """Remove the container and its anonymous volumes; the named volume is kept."""
        self.container.remove(force=True, v=True)

    def replace_folder(self, source: Path, target: str) -> None:
        """Replace a folder in the container by a copy of a host folder.

        Args:
            source: Host folder to copy.
            target: Container path; anything already there is deleted first. Its parent
                folder must exist.
        """
        removal = self.container.exec_run(["rm", "-rf", target])
        if removal.exit_code != 0:
            pytest.fail(
                f"rm -rf {target} exited with {removal.exit_code}: "
                f"{removal.output.decode(errors='replace')}\n{self.logs()}"
            )
        destination = PurePosixPath(target)
        # the daemon takes files only as a tar archive, which it unpacks in an existing folder
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            tar.add(source, arcname=destination.name)
        self.container.put_archive(str(destination.parent), archive.getvalue())

    def logs(self) -> str:
        """The end of the container's log.

        Returns:
            The last lines of stdout and stderr.
        """
        return self.container.logs(tail=100).decode(errors="replace")

    def request(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        """Send one HTTP request to the service.

        Args:
            method: HTTP method.
            path: Path of the endpoint.
            **kwargs: Passed to `httpx2.request`.

        Returns:
            The response, whatever its status.
        """
        try:
            return httpx2.request(
                method,
                f"{self._base_url()}{path}",
                timeout=self.REQUEST_SECONDS,
                **kwargs,
            )
        except httpx2.HTTPError as error:
            pytest.fail(f"{method} {path} failed: {error!r}\n{self.logs()}")

    def request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send one HTTP request that must succeed.

        Args:
            method: HTTP method.
            path: Path of the endpoint.
            **kwargs: Passed to `httpx2.request`.

        Returns:
            The decoded body of the 200 response; any other status fails the test with the
            response and the container's log.
        """
        response = self.request(method, path, **kwargs)
        if response.status_code != 200:
            pytest.fail(
                f"{method} {path} answered {response.status_code}: {response.text}\n"
                f"{self.logs()}"
            )
        return response.json()

    def _base_url(self) -> str:
        """The service's address on the host; asked each time, as a restart may change the port."""
        self.container.reload()
        bindings = self.container.ports.get("8000/tcp")
        if not bindings:
            # a stopped container publishes no ports
            pytest.fail(
                f"port 8000 of the {self.container.status} container is not published:\n"
                f"{self.logs()}"
            )
        return f"http://{bindings[0]['HostIp']}:{bindings[0]['HostPort']}"

    def _wait_until_healthy(self) -> None:
        """Poll `/health` until it answers 200; fail with the log if the container stops or
        takes too long."""
        deadline = time.monotonic() + self.STARTUP_SECONDS
        while time.monotonic() < deadline:
            self.container.reload()
            if self.container.status != "running":
                pytest.fail(f"the container stopped during startup:\n{self.logs()}")
            try:
                response = httpx2.get(f"{self._base_url()}/health", timeout=5)
            except httpx2.TransportError:
                # expected while the server is still starting
                time.sleep(0.5)
                continue
            if response.status_code == 200:
                return
            else:
                pytest.fail(
                    f"/health answered {response.status_code}: {response.text}\n"
                    f"{self.logs()}"
                )
        pytest.fail(
            f"no answer from /health within {self.STARTUP_SECONDS} s:\n{self.logs()}"
        )
