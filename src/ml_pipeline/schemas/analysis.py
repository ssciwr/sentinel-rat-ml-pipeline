"""Schemas for ML pipeline requests and responses."""

from pydantic import BaseModel

from ml_pipeline.core.types import Detection, ModelInfo


class ImageResult(BaseModel):
    """Analysis result of one requested image."""

    image_path: str
    detection_model: ModelInfo
    classification_model: ModelInfo
    detections: list[Detection]


class AnalyzeResponse(BaseModel):
    """One result per requested image that could be read, in request order."""

    results: list[ImageResult]
