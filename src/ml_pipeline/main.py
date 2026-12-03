"""ML Pipeline - Animal detection and species classification service."""

from fastapi import FastAPI

from ml_pipeline.api.routes import router as api_router
from ml_pipeline.config import Settings


def create_app(settings: Settings) -> FastAPI:
    """Create the application around the given settings.

    Args:
        settings: The service settings; routes read them from `app.state.settings`.

    Returns:
        A new app without a session; the models are built on the first request that needs
        them (see `api.routes.get_session`).
    """
    app = FastAPI(title="ML Pipeline", version="0.1.0")
    app.state.settings = settings
    app.state.session = None
    app.include_router(api_router, prefix="/api/v1")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "ml-pipeline", "docs": "/docs", "health": "/health"}

    return app


app = create_app(Settings())


def main() -> None:
    """Serve the module-level app on the port of its settings."""
    import uvicorn  # type: ignore[import-untyped]

    uvicorn.run(app, host="0.0.0.0", port=app.state.settings.ML_PIPELINE_PORT)


if __name__ == "__main__":
    main()
