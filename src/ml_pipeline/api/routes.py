"""API endpoints."""

import logging
from collections.abc import Mapping
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request, status

from ml_pipeline.analysis.pipeline import analyze_images
from ml_pipeline.analysis.schemas import AnalyzeResponse
from ml_pipeline.api.schemas import AnalyzeRequest, SessionRequest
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


def _uploaded_or_env_config(
    uploaded: Mapping[str, Any] | None, variable: str, request: Request
) -> ConfigSource:
    """The uploaded config of a role, or the config file named by the role's env setting.

    Args:
        uploaded: The uploaded config, or None.
        variable: Name of the role's setting (`DETECTOR_CONFIG` / `CLASSIFIER_CONFIG`).
        request: The request, whose app holds the settings.

    Raises:
        SessionConfigError: Nothing was uploaded and the env setting is unset, or its config file
            cannot be read.
    """
    if uploaded is not None:
        return ConfigSource.from_request(uploaded)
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


def _build_session_from(
    request: Request,
    detector_values: Mapping[str, Any] | None = None,
    classifier_values: Mapping[str, Any] | None = None,
) -> Session:
    """Build a session; a role without an uploaded config uses its env config file."""
    return build_session(
        _uploaded_or_env_config(detector_values, "DETECTOR_CONFIG", request),
        _uploaded_or_env_config(classifier_values, "CLASSIFIER_CONFIG", request),
        ModelRegistry.lookup,
    )


def get_session(request: Request) -> Session:
    """The running session, built from the env settings on first use.

    Only one client sends requests, one at a time, so building needs no lock.

    Raises:
        HTTPException: 503 if the session cannot be built; the next request tries again.
    """
    if request.app.state.session is None:
        try:
            request.app.state.session = _build_session_from(request)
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


@router.post("/session", response_model=SessionInfo, status_code=status.HTTP_200_OK)
def create_session(
    request: Request, payload: SessionRequest | None = None
) -> SessionInfo:
    """Build a new session and replace the running one.

    Each role takes its uploaded config if given, else its env setting; without a body both come
    from env. The new session is fully built before it replaces the old one, so a failed build
    leaves the old session running.

    Raises:
        HTTPException: 422 for a missing or invalid config, 502 if weights cannot be downloaded.
    """
    if payload is None:
        detector_values, classifier_values = None, None
    else:
        detector_values, classifier_values = payload.detector, payload.classifier
    try:
        session = _build_session_from(request, detector_values, classifier_values)
    except WeightsDownloadError as error:
        logging.getLogger(__name__).exception("building the requested session failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error
    except SessionConfigError as error:
        # a client error: a warning with the traceback, not an error of the service
        logging.getLogger(__name__).warning(
            "the requested session config is invalid", exc_info=True
        )
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)
        ) from error
    request.app.state.session = session
    return session.info()
