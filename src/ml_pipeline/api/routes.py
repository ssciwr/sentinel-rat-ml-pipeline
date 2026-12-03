"""API endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, status

from ml_pipeline.analysis.pipeline import analyze_images
from ml_pipeline.analysis.schemas import AnalyzeResponse
from ml_pipeline.api.schemas import AnalyzeRequest
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import read_config
from ml_pipeline.core.detector import Detector
from ml_pipeline.registry import ModelRegistry

router = APIRouter()


def _build_model(variable: str, request: Request) -> Detector | Classifier:
    """Build the model of the config file named by a setting (`DETECTOR_CONFIG` /
    `CLASSIFIER_CONFIG`); an unset setting is a RuntimeError naming it."""
    path = getattr(request.app.state.settings, variable)
    if path is None:
        raise RuntimeError(
            f"no model configured: set the {variable} environment variable to a model config file"
        )
    values = read_config(path)
    model_class = ModelRegistry.lookup(values).load()
    return model_class.from_config(model_class.Config.model_validate(values))


def get_models(request: Request) -> tuple[Detector, Classifier]:
    """The running detector and classifier, built from the settings on first use.

    Only one client sends requests, one at a time, so building needs no lock. Errors propagate
    and nothing is kept, so the next request tries again.
    """
    if request.app.state.models is None:
        request.app.state.models = (
            _build_model("DETECTOR_CONFIG", request),
            _build_model("CLASSIFIER_CONFIG", request),
        )
    return request.app.state.models


CurrentModels = Annotated[tuple[Detector, Classifier], Depends(get_models)]


@router.post("/analyze", response_model=AnalyzeResponse, status_code=status.HTTP_200_OK)
def analyze(
    payload: AnalyzeRequest, request: Request, models: CurrentModels
) -> AnalyzeResponse:
    """Analyse the requested images, with paths relative to the watch folder (read at request time)."""
    detector, classifier = models
    return analyze_images(
        payload.image_paths,
        detector,
        classifier,
        request.app.state.settings.WATCH_FOLDER_DOCKER,
    )
