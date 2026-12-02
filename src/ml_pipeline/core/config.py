"""Model config files and the bases of the model configs: the keys every backend shares,
validated once when parsed."""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import yaml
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
            Classifications may lie up to a relative 1e-6 below it (float tolerance).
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


def read_config(path: str | Path) -> dict[str, Any]:
    """Read a model config file.

    Args:
        path: The YAML config file.

    Returns:
        Its top-level mapping, including the `type` key.

    Raises:
        FileNotFoundError: The config file does not exist.
        UnicodeDecodeError: The file is not UTF-8 text.
        yaml.YAMLError: The file is not valid YAML.
        TypeError: The file's top level is not a mapping.
    """
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, Mapping):
        raise TypeError(f"config {path} must contain a mapping at the top level")
    return dict(config)
