"""TruthTrace AI FastAPI entrypoint, WebSocket progress stream, and static asset setup."""

import asyncio
from contextlib import asynccontextmanager
import sys

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from backend.config import get_settings
from backend.database import SessionLocal, init_db
from backend.models.db_models import AgentResult, Investigation
from backend.routes import investigations, pages, system, vault
from backend.services.investigation_queue import InvestigationJobWorker


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response


def _install_windows_disconnect_filter() -> None:
    """Suppress benign WinError 10054 callbacks from Proactor transport when media clients abort 206 streams."""
    if sys.platform != "win32":
        return
    loop = asyncio.get_running_loop()
    default_handler = loop.get_exception_handler()

    def _ignore_winerror_10054(active_loop, context):
        exc = context.get("exception")
        msg = str(context.get("message", ""))
        if (
            isinstance(exc, ConnectionResetError)
            and getattr(exc, "winerror", None) == 10054
            and "_ProactorBasePipeTransport" in msg
        ):
            return
        if default_handler:
            default_handler(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(_ignore_winerror_10054)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _install_windows_disconnect_filter()
    cfg = get_settings()
    cfg.ensure_directories()
    init_db()
    worker = InvestigationJobWorker()
    worker.start()
    try:
        yield
    finally:
        worker.stop()


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description="Multi-Module Digital Media Forensics and Evidence Investigation Platform",
        lifespan=lifespan,
    )

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://{cfg.app_host}:{cfg.app_port}", f"http://localhost:{cfg.app_port}"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    app.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    app.include_router(pages.router)
    app.include_router(investigations.router)
    app.include_router(vault.router)
    app.include_router(system.router)

    @app.websocket("/ws/investigations/{investigation_id}")
    async def investigation_progress_ws(websocket: WebSocket, investigation_id: str):
        await websocket.accept()
        try:
            last_snapshot = None
            while True:
                db = SessionLocal()
                try:
                    inv = db.query(Investigation).filter_by(id=investigation_id).first()
                    if not inv:
                        await websocket.send_json({"error": "Investigation not found"})
                        break
                    agents = db.query(AgentResult).filter_by(investigation_id=investigation_id).all()
                    snapshot = {
                        "investigation_id": inv.id,
                        "status": inv.status,
                        "agents": [
                            {
                                "agent_name": a.agent_name,
                                "display_name": a.display_name,
                                "status": a.status,
                                "confidence_level": a.confidence_level,
                                "summary": a.summary,
                                "duration_ms": a.duration_ms,
                                "error_message": a.error_message,
                            }
                            for a in agents
                        ],
                    }
                finally:
                    db.close()

                if snapshot != last_snapshot:
                    await websocket.send_json(snapshot)
                    last_snapshot = snapshot
                if snapshot["status"] in {"completed", "partially_completed", "failed"}:
                    break
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            pass

    return app


app = create_app()
