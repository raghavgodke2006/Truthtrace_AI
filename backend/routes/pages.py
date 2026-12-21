"""HTML frontend page routes rendered via Jinja2."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.db_models import Investigation


cfg = get_settings()
templates = Jinja2Templates(directory=str(cfg.templates_dir))
router = APIRouter(tags=["pages"])


@router.get("/", response_class=HTMLResponse)
def dashboard_page(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"active_page": "dashboard"})


@router.get("/new", response_class=HTMLResponse)
def new_investigation_page(request: Request):
    return templates.TemplateResponse(
        request,
        "new_investigation.html",
        {
            "active_page": "new",
            "max_upload_mb": cfg.max_upload_size_mb,
            "max_audio_hours": cfg.max_audio_analysis_hours,
            "transcription_max_seconds": cfg.audio_transcription_max_seconds,
        },
    )


@router.get("/investigations/{investigation_id}", response_class=HTMLResponse)
def investigation_detail_page(request: Request, investigation_id: str, db: Session = Depends(get_db)):
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return templates.TemplateResponse(
        request,
        "investigation_detail.html",
        {"active_page": "history", "investigation_id": investigation_id},
    )


@router.get("/vault", response_class=HTMLResponse)
def vault_page(request: Request):
    return templates.TemplateResponse(request, "vault.html", {"active_page": "vault"})


@router.get("/history", response_class=HTMLResponse)
def history_page(request: Request):
    return templates.TemplateResponse(request, "history.html", {"active_page": "history"})


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    return templates.TemplateResponse(request, "settings.html", {"active_page": "settings"})
