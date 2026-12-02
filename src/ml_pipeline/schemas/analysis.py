"""Schemas for ML pipeline requests and responses."""

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class AnalyzeRequest(BaseModel):
    image_paths: list[str] = Field(min_length=1)


class ModelInfo(BaseModel):
    name: str
    version: str | None = None
    description: str | None = None


class BoundingBox(BaseModel):
    """Bounding box in coordinates relative to the image size (0-1)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Taxon(BaseModel):
    """Taxonomy of one species class, as configured for a classifier's output index, or of a
    higher taxon that a classifier rolled several classes up to."""

    # Taxonomy comes from config files: a misspelled key must be an error, not silently dropped.
    model_config = ConfigDict(extra="forbid")

    kingdom: str | None = None
    phylum: str | None = None
    class_name: str | None = None
    order: str | None = None
    family: str | None = None
    genus: str | None = (
        None  # None for family/order-level classes and labels without taxonomy
    )
    species: str | None = None
    common_name: str | None = None

    @field_validator(
        "kingdom",
        "phylum",
        "class_name",
        "order",
        "family",
        "genus",
        "species",
        "common_name",
    )  # not "*": subclasses add non-name fields such as Classification.confidence
    @classmethod
    def _reject_blank_names(cls, name: str | None, info: ValidationInfo) -> str | None:
        """Reject empty or whitespace-only names; unknown is None. A blank name would be an
        unnamed taxon and silently break the rollup's gap rule."""
        if name is not None and not name.strip():
            raise ValueError(
                f"{info.field_name} must not be blank; use null for an unknown name"
            )
        return name


class Classification(Taxon):
    """A taxon with the classifier's confidence for it."""

    confidence: float


class Detection(BaseModel):
    detected_class: str
    confidence: float
    bbox: BoundingBox
    classifications: list[Classification] = []


class ImageResult(BaseModel):
    """Analysis result of one requested image."""

    image_path: str
    detection_model: ModelInfo
    classification_model: ModelInfo
    detections: list[Detection]


class AnalyzeResponse(BaseModel):
    """One result per requested image that could be read, in request order."""

    results: list[ImageResult]
