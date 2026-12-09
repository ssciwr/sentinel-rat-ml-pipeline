"""Versioned, self-contained ONNX model bundles from disk or the Hub."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import yaml

from ml_pipeline.backends.onnx.manifest import Manifest
from ml_pipeline.core import hub


@dataclass(frozen=True)
class _BundleSource:
    """One directory or one immutable Hub revision containing the bundle files."""

    local: Path | None
    repo: str | None
    revision: str | None

    @classmethod
    def select(
        cls, local: str | Path | None, repo: str | None, revision: str | None
    ) -> Self:
        """Take the local directory if given, else the Hub revision. The deployment config has
        already checked that exactly one complete source is given."""
        if local is not None:
            return cls(local=Path(local), repo=None, revision=None)
        else:
            # one spelling per commit, so the reported weights do not depend on the config's case
            return cls(local=None, repo=repo, revision=revision.lower())

    def file(self, filename: str) -> Path:
        """Get one already validated relative filename from the selected source."""
        if self.local is not None:
            root = self.local.resolve()
            candidate = root / filename
            if not candidate.resolve().is_relative_to(root):
                raise ValueError(
                    f"bundle file {filename!r} resolves outside {self.local}"
                )
            if not candidate.is_file():
                raise FileNotFoundError(f"bundle file not found: {candidate}")
            return candidate

        return hub.download(self.repo, filename, self.revision)

    def describe(self, filename: str) -> str:
        """Name the graph location for the session response."""
        if self.local is not None:
            return str(self.local / filename)
        return f"hf:{self.repo}/{filename}@{self.revision}"


@dataclass(frozen=True)
class OnnxBundle:
    """Manifest and graph resolved from a complete serving bundle.

    Attributes:
        manifest: Validated serving contract from config.yaml.
        graph_path: Local path of the declared model graph.
        weights: The graph location reported by the session.
        card: Text of the bundle's README.md (the model card).
    """

    manifest: Manifest
    graph_path: Path
    weights: str
    card: str

    @classmethod
    def load(
        cls,
        role: Literal["classifier", "detector"],
        *,
        bundle_path: str | Path | None,
        hf_repo: str | None,
        hf_revision: str | None,
    ) -> Self:
        """Read a versioned bundle and require its card and graph to exist.

        Args:
            role: Model role selected by the deployment.
            bundle_path: Local directory containing the bundle.
            hf_repo: Hub repository containing the bundle, instead of bundle_path.
            hf_revision: Full commit hash of the Hub repository; required with hf_repo.

        Returns:
            Bundle with a validated manifest, graph path and model card text.

        Raises:
            ValueError: The manifest or role is invalid.
            FileNotFoundError: A required local bundle file is missing.
            WeightsDownloadError: A required bundle file could not be fetched from the Hub.
        """
        source = _BundleSource.select(bundle_path, hf_repo, hf_revision)
        manifest_path = source.file("config.yaml")
        try:
            manifest = Manifest.model_validate(
                yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
            )
        except yaml.YAMLError as error:
            raise ValueError(f"invalid ONNX bundle config.yaml: {error}") from error

        if manifest.role != role:
            raise ValueError(
                f"the {role} deployment needs a {role} bundle, got {manifest.role}"
            )

        card = source.file("README.md").read_text(encoding="utf-8")
        return cls(
            manifest,
            source.file(manifest.model_file),
            source.describe(manifest.model_file),
            card,
        )
