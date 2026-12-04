"""The service's Docker image and the containers the end-to-end tests run from it."""

import subprocess
import time
from pathlib import Path
from typing import Any, Self

import httpx2
import pytest


class ServiceContainer:
    """One running container of the service's image, started with the baseline configs.

    Every container shares the named volume `VOLUME` at `/models`, so models are downloaded
    only once. Build one with `start` after `build_image`.

    Args:
        container_id: Id of a started container.
    """

    IMAGE = "sentinel-rat-ml-pipeline:e2e"
    VOLUME = "sentinel-rat-e2e-models"
    DETECTOR_CONFIG = "configs/speciesnet_detector.yaml"
    CLASSIFIER_CONFIG = "configs/speciesnet_classifier.yaml"
    STARTUP_SECONDS = 120
    # the first session build downloads about 1 GB
    REQUEST_SECONDS = 1800

    def __init__(self, container_id: str):
        self.container_id = container_id

    @staticmethod
    def _docker(*arguments: str) -> str:
        """Run a docker command and return its stdout; a failing command fails the test."""
        completed = subprocess.run(
            ["docker", *arguments], capture_output=True, text=True, check=False
        )
        if completed.returncode != 0:
            pytest.fail(
                f"docker {' '.join(arguments)} exited with {completed.returncode}:\n"
                f"{completed.stdout[-5000:]}\n{completed.stderr[-5000:]}"
            )
        return completed.stdout

    @classmethod
    def build_image(cls, context: Path) -> None:
        """Build the service's image.

        Args:
            context: The repository root, holding the Dockerfile.
        """
        cls._docker("build", "-t", cls.IMAGE, str(context))

    @classmethod
    def start(cls, images: Path) -> Self:
        """Start a container and wait until it answers `/health`.

        Args:
            images: Host folder mounted read-only as the watch folder.

        Returns:
            The running container, in which nothing has been loaded yet.
        """
        container = cls(
            cls._docker(
                "run",
                "--detach",
                # Docker picks a free host port
                "--publish",
                "127.0.0.1::8000",
                "--env",
                f"DETECTOR_CONFIG={cls.DETECTOR_CONFIG}",
                "--env",
                f"CLASSIFIER_CONFIG={cls.CLASSIFIER_CONFIG}",
                "--volume",
                f"{cls.VOLUME}:/models",
                "--volume",
                f"{images}:/data/images:ro",
                cls.IMAGE,
            ).strip()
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
        self._docker("restart", self.container_id)
        self._wait_until_healthy()

    def remove(self) -> None:
        """Remove the container and its anonymous volumes; the named volume is kept."""
        self._docker("rm", "--force", "--volumes", self.container_id)

    def replace_folder(self, source: Path, target: str) -> None:
        """Replace a folder in the container by a copy of a host folder.

        Args:
            source: Host folder to copy.
            target: Container path; anything already there is deleted first.
        """
        self._docker("exec", self.container_id, "rm", "-rf", target)
        self._docker("cp", str(source), f"{self.container_id}:{target}")

    def logs(self) -> str:
        """The end of the container's log.

        Returns:
            The last lines of stdout and stderr.
        """
        completed = subprocess.run(
            ["docker", "logs", "--tail", "100", self.container_id],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        return completed.stdout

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
        address = self._docker("port", self.container_id, "8000/tcp").splitlines()[0]
        return f"http://{address}"

    def _wait_until_healthy(self) -> None:
        """Poll `/health` until it answers 200; fail with the log if the container stops or
        takes too long."""
        deadline = time.monotonic() + self.STARTUP_SECONDS
        while time.monotonic() < deadline:
            state = self._docker(
                "inspect", "--format", "{{.State.Running}}", self.container_id
            )
            if state.strip() != "true":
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
