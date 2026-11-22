"""The ASGI app: ``create_app()`` for an ASGI server (Phase 6).

No ASGI server is installed in this project yet (installing one is a download
that waits for the owner), so there is no ``serve`` command; tests drive the app
in process. ``create_app`` configures the allowlist logging itself, since a
server started outside the CLI never runs the CLI's callback. Run a server with
its own logging config off (uvicorn: ``log_config=None``) so its access log goes
through the same chain.

A store failure inside a handler is answered 500 (the platform retries); the
error is logged as type and frames only, like every exception.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.api.messenger import router
from fashioncs.config import Settings, get_settings
from fashioncs.db.engine import create_engine, create_session_factory
from fashioncs.obs.logging import configure_logging

log = structlog.get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    sessions: async_sessionmaker[AsyncSession] | None = None,
    clock: Callable[[], datetime] | None = None,
    configure: bool = True,
) -> FastAPI:
    """The webhook app; ``sessions`` and ``clock`` are injected by tests."""
    if configure:
        # Before the settings load: a refused setting is then logged by the
        # allowlist chain (field and type), not printed by the default hook.
        configure_logging()
    settings = settings or get_settings()
    if configure:
        configure_logging(settings.log_level)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.sessions = sessions or create_session_factory(create_engine(settings))
    app.state.clock = clock
    app.include_router(router)

    @app.exception_handler(Exception)
    async def _failed(request: Request, exc: Exception) -> Response:
        log.error("request_failed", exc_info=exc)
        return PlainTextResponse("error", status_code=500)

    return app
