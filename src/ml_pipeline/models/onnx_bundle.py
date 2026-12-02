"""Versioned, self-contained ONNX model bundles from disk or the Hub."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    Tag,
    model_validator,
)

from ml_pipeline.core import hub
from ml_pipeline.core.config import NonEmptyStr
from ml_pipeline.core.types import ModelInfo, Taxonomy


class _ManifestRecord(BaseModel):
    """Strict record shared by the manifest and its nested nodes."""

    model_config = ConfigDict(extra="forbid", strict=True)


class _ModelInfo(ModelInfo):
    """The identity of this version of the model."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: Annotated[str, Field(min_length=1)]
    version: Annotated[str, Field(min_length=1)]


class _TensorSpec(_ManifestRecord):
    """ONNX tensor name, element type, and shape, using null for a dynamic dimension."""

    name: Annotated[str, Field(min_length=1)]
    dtype: Literal["float32"]
    shape: list[NonNegativeInt | None]


class _OutputSpec(_TensorSpec):
    """Version 1 expects probabilities in the model output."""

    score_semantics: Literal["probabilities"]


class _TransformSpec(_ManifestRecord):
    """One ordered transform with data-only positional and keyword arguments."""

    name: str
    args: list[JsonValue] = Field(default_factory=list)
    kwargs: dict[str, JsonValue] = Field(default_factory=dict)


def _require_unique(labels: list[str]) -> list[str]:
    """Reject repeated detector labels: class indices must name distinct classes."""
    if len(set(labels)) != len(labels):
        raise ValueError(f"detector labels must be unique, got {labels!r}")
    return labels


def _classes_kind(classes: object) -> Literal["labels", "taxonomy"]:
    """Choose how to validate manifest classes: a list that starts with a string is meant as
    detector labels, everything else as a taxonomy. Trying both would bury the real error of a
    large taxonomy under one "not a string" error per entry."""
    if isinstance(classes, list) and classes and isinstance(classes[0], str):
        return "labels"
    else:
        return "taxonomy"


class _Manifest(_ManifestRecord):
    """Version 1 of the inference contract encoded by config.yaml."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    role: Literal["classifier", "detector"]
    info: _ModelInfo
    model_file: str
    opsets: Annotated[dict[Literal["ai.onnx"], PositiveInt], Field(min_length=1)]
    input: _TensorSpec
    output: _OutputSpec
    # a classifier's taxonomy or a detector's labels; the validator below matches it to the role
    classes: Annotated[
        Annotated[Taxonomy, Tag("taxonomy")]
        | Annotated[
            list[NonEmptyStr],
            Field(min_length=1),
            AfterValidator(_require_unique),
            Tag("labels"),
        ],
        Discriminator(_classes_kind),
    ]
    preprocessing: Annotated[list[_TransformSpec], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_contract(self) -> Self:
        """Validate the common image and role-specific output contracts."""
        filename = PurePosixPath(self.model_file)
        if (
            filename.is_absolute()
            or ".." in filename.parts
            or "\\" in self.model_file
            or "\x00" in self.model_file
            or filename.as_posix() != self.model_file
            or filename.suffix != ".onnx"
        ):
            raise ValueError(
                "model_file must be a relative .onnx file within the bundle"
            )

        image = self.input.shape
        if (
            len(image) != 4
            or image[0] not in (1, None)
            or image[1] != 3
            or 0 in image[2:]
        ):
            raise ValueError(
                "input shape must be [1 or null, 3, H, W] with positive or dynamic H and W"
            )

        output = self.output.shape
        if self.role == "classifier":
            if not isinstance(self.classes, Taxonomy):
                raise ValueError(
                    "classifier classes must be taxonomy entries in output order"
                )
            if (
                len(output) != 2
                or output[0] not in (1, None)
                or output[1] != len(self.classes.root)
            ):
                raise ValueError(
                    "classifier output shape must be [1 or null, C] for the configured class count"
                )
        else:
            if not isinstance(self.classes, list):
                raise ValueError(
                    "detector classes must be label strings in output order"
                )
            if len(output) != 3 or output[0] not in (1, None) or output[2] != 6:
                raise ValueError("detector output shape must be [1 or null, K, 6]")
        return self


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

    manifest: _Manifest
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
            manifest = _Manifest.model_validate(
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
