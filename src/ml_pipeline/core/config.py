"""Bases of the model configs: the keys every backend shares, validated once when parsed."""

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from ml_pipeline.core.types import ModelInfo

type NonEmptyStr = Annotated[str, Field(min_length=1)]


def _empty_if_none(node: Any) -> Any:
    """Read `None` as an empty mapping; anything else is left to the field's own validation."""
    if node is None:
        return {}
    else:
        return node


# A mapping node whose bare YAML key (`None`) means empty. It is part of the field's type, not a
# validator method: same-named validators of two config bases would override each other.
type EmptyIfNone[Node] = Annotated[Node, BeforeValidator(_empty_if_none)]


class ModelConfig(BaseModel):
    """The keys of every model config.

    Attributes:
        type: Name of the model class.
        conf_limit: Minimum confidence of returned detections / classifications, in [0, 1].
    """

    # configs come from files and clients: a misspelled key must be an error, not ignored
    model_config = ConfigDict(extra="forbid")

    type: str
    # strict: "0.5" or `true` in a config is a mistake, not a number (ints stay valid)
    conf_limit: float = Field(strict=True, ge=0, le=1)


class DetectorConfig(ModelConfig):
    """The keys of every detector config.

    Attributes:
        label_map: Renaming of the model's labels; a missing or bare key means none.
    """

    label_map: EmptyIfNone[dict[NonEmptyStr, NonEmptyStr]] = Field(default_factory=dict)


class ClassifierConfig(ModelConfig):
    """The keys of every classifier config."""


class InfoConfig(BaseModel):
    """The `info` node of a config.

    It is separate from `ModelInfo` so that unknown keys are errors in configs while the API
    schema stays unchanged.

    Attributes:
        name: Name of the model.
        version: Optional version of the model.
        description: Optional description of the model.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str | None = None
    description: str | None = None

    def to_model_info(self) -> ModelInfo:
        """The info a running model reports.

        Returns:
            The same values as a `ModelInfo`.
        """
        return ModelInfo(**self.model_dump())
