"""Schemas of the session endpoints: model cards of the running models and new-session requests."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ml_pipeline.core.types import ModelInfo


class ModelCard(BaseModel):
    """Fields every model card has; `DetectorCard` and `ClassifierCard` add their role's fields."""

    # a card carries exactly its role's fields
    model_config = ConfigDict(extra="forbid")

    type: str  # model class, e.g. "SpeciesnetDetector"
    info: ModelInfo
    source: str  # the config file path, or "request" for an uploaded config
    conf_limit: float
    weights: str  # the model_path, or "hf:<repo>/<filename>[@<revision>]"
    card: str  # model card text: the bundle's README.md for ONNX models, else a generated default


class DetectorCard(ModelCard):
    """Model card of the running detector."""

    role: Literal["detector"]
    labels: list[str]  # the labels the detector returns (label_map applied)


class ClassifierCard(ModelCard):
    """Model card of the running classifier."""

    role: Literal["classifier"]
    num_classes: int


class SessionInfo(BaseModel):
    """The running session: when it was built and the cards of its models."""

    created_at: datetime
    # detector first, then classifier; `role` decides the card type
    models: list[Annotated[DetectorCard | ClassifierCard, Field(discriminator="role")]]
