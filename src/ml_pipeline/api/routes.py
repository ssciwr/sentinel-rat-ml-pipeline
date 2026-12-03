"""API endpoints."""

import logging
from typing import Annotated

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request, status

from ml_pipeline.analysis.pipeline import analyze_images
from ml_pipeline.analysis.schemas import AnalyzeResponse
from ml_pipeline.api.schemas import AnalyzeRequest
from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.registry import ModelRegistry
from ml_pipeline.session.schemas import SessionInfo
from ml_pipeline.session.session import (
    ConfigSource,
    Session,
    SessionConfigError,
    build_session,
)

router = APIRouter()


def _env_config(variable: str, request: Request) -> ConfigSource:
    """The config file named by a role's env setting.

    Args:
        variable: Name of the role's setting (`DETECTOR_CONFIG` / `CLASSIFIER_CONFIG`).
        request: The request, whose app holds the settings.

    Raises:
        SessionConfigError: The env setting is unset, or its config file cannot be read.
    """
    path = getattr(request.app.state.settings, variable)
    if path is None:
        raise SessionConfigError(
            f"no model configured: set the {variable} environment variable to a model config file"
        )
    try:
        return ConfigSource.from_file(path)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        # anticipated: the configured file is missing, unreadable, not UTF-8 text (UnicodeDecodeError
        # is a ValueError) or not a YAML mapping
        raise SessionConfigError(
            f"{variable}={path}: {type(error).__name__}: {error}"
        ) from error


def get_session(request: Request) -> Session:
    """The running session, built from the env settings on first use.

    Only one client sends requests, one at a time, so building needs no lock.

    Raises:
        HTTPException: 503 if the session cannot be built; the next request tries again.
    """
    if request.app.state.session is None:
        try:
            request.app.state.session = build_session(
                _env_config("DETECTOR_CONFIG", request),
                _env_config("CLASSIFIER_CONFIG", request),
                ModelRegistry.lookup,
            )
        except (SessionConfigError, WeightsDownloadError) as error:
            # anticipated: the server's models are not (correctly) configured or not downloadable;
            # the client gets the reason, the log keeps the traceback
            logging.getLogger(__name__).exception("building the session failed")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
            ) from error
    return request.app.state.session


CurrentSession = Annotated[Session, Depends(get_session)]


@router.post("/analyze", response_model=AnalyzeResponse, status_code=status.HTTP_200_OK)
def analyze(
    payload: AnalyzeRequest, request: Request, session: CurrentSession
) -> AnalyzeResponse:
    """Analyse the requested images, with paths relative to the watch folder (read at request time)."""
    return analyze_images(
        payload.image_paths,
        session.detector,
        session.classifier,
        request.app.state.settings.WATCH_FOLDER_DOCKER,
    )


@router.get("/session", response_model=SessionInfo, status_code=status.HTTP_200_OK)
def read_session(session: CurrentSession) -> SessionInfo:
    """Model cards of the running models (the session is built first if there is none)."""
    return session.info()
