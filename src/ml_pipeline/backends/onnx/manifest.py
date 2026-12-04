"""The serving manifest (`config.yaml`) of an ONNX model bundle."""

from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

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

from ml_pipeline.core.config import NonEmptyStr
from ml_pipeline.core.types import ModelInfo, Taxonomy

# the units of a detector's box corners, shared with the detector that converts them
BoxCoordinates = Literal["relative", "input_pixels"]


class _ManifestRecord(BaseModel):
    """Strict record shared by the manifest and its nested nodes."""

    model_config = ConfigDict(extra="forbid", strict=True)


class _ModelInfo(ModelInfo):
    """The identity of this version of the model."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: Annotated[str, Field(min_length=1)]
    version: Annotated[str, Field(min_length=1)]


class TensorSpec(_ManifestRecord):
    """ONNX tensor name, element type, and shape, using null for a dynamic dimension."""

    name: Annotated[str, Field(min_length=1)]
    dtype: Literal["float32"]
    shape: list[NonNegativeInt | None]


class _OutputSpec(TensorSpec):
    """Version 1 expects probabilities in the model output. A detector also declares the units
    of its box corners."""

    score_semantics: Literal["probabilities"]
    # no default for detectors, as guessing the units would silently misplace boxes; optional
    # here only because the manifest validator ties the key to the role
    box_coordinates: BoxCoordinates | None = None


class TransformSpec(_ManifestRecord):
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


class Manifest(_ManifestRecord):
    """The inference contract encoded by config.yaml.

    `schema_version` names the format of this contract. 1 is currently the only version; any
    future change of the format becomes version 2, and so on.
    """

    # a range of one value, as pydantic has no `eq` bound and `Literal[1]` would also accept
    # True and 1.0, even in strict mode
    schema_version: Annotated[int, Field(ge=1, le=1)]
    role: Literal["classifier", "detector"]
    info: _ModelInfo
    model_file: str
    opsets: Annotated[dict[Literal["ai.onnx"], PositiveInt], Field(min_length=1)]
    input: TensorSpec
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
    preprocessing: Annotated[list[TransformSpec], Field(min_length=1)]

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
            if self.output.box_coordinates is not None:
                raise ValueError("output.box_coordinates is only allowed for detectors")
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
            if self.output.box_coordinates is None:
                raise ValueError("output.box_coordinates is required for detectors")
            if len(output) != 3 or output[0] not in (1, None) or output[2] != 6:
                raise ValueError("detector output shape must be [1 or null, K, 6]")
        return self
