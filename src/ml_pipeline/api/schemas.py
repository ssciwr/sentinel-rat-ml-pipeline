"""Request schemas of the API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AnalyzeRequest(BaseModel):
    image_paths: list[str] = Field(min_length=1)


class SessionRequest(BaseModel):
    """Request for a new session: complete model configs (the YAML keys, as JSON objects) per role.

    A role without a config is built from its env setting (`DETECTOR_CONFIG` / `CLASSIFIER_CONFIG`).
    """

    # a misspelled role must be an error, not a silent rebuild of that role from env
    model_config = ConfigDict(extra="forbid")

    detector: dict[str, Any] | None = None
    classifier: dict[str, Any] | None = None
