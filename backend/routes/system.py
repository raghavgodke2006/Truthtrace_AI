"""System health, dashboard KPIs, Ollama configuration, and database backup routes."""

import os
from pathlib import Path
import shutil
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import create_database_backup, get_db
from backend.models.db_models import AgentResult, Evidence, Investigation
from backend.services.media_service import (
    resolve_exiftool_executable,
    resolve_ffmpeg_executable,
    resolve_ffprobe_executable,
)
from backend.services.ollama_service import OllamaService
from backend.utils.security import verify_api_access


router = APIRouter(prefix="/api/system", tags=["system"])


class OllamaConfigRequest(BaseModel):
    model: str
    base_url: str | None = None


@router.get("/dashboard")
def get_dashboard_summary(
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Return dashboard KPIs, recent investigations, module activity counts, and Ollama status."""
    total_investigations = db.query(Investigation).count()
    total_files = db.query(Evidence).count()
    completed = db.query(Investigation).filter(Investigation.status.in_(["completed", "partially_completed"])).count()
    pending = db.query(Investigation).filter(Investigation.status.in_(["pending", "running"])).count()
    suspicious = db.query(Investigation).filter(Investigation.suspicious_indicator_count > 0).count()

    recent = (
        db.query(Investigation)
        .order_by(Investigation.created_at.desc())
        .limit(8)
        .all()
    )
    recent_list = []
    for inv in recent:
        ev = db.query(Evidence).filter_by(investigation_id=inv.id).first()
        recent_list.append(
            {
                "id": inv.id,
                "title": inv.title,
                "media_type": inv.media_type,
                "status": inv.status,
                "overall_assessment": inv.overall_assessment,
                "suspicious_indicator_count": inv.suspicious_indicator_count,
                "created_at": inv.created_at.isoformat(),
                "filename": ev.original_filename if ev else None,
            }
        )

    # Media breakdown for Chart.js
    media_counts = {
        "image": db.query(Investigation).filter_by(media_type="image").count(),
        "video": db.query(Investigation).filter_by(media_type="video").count(),
        "audio": db.query(Investigation).filter_by(media_type="audio").count(),
    }

    # Latest status per module across platform
    agent_stats = {}
    for name in ("image_forensics", "audio_forensics", "metadata_analysis", "source_verification", "evidence_synthesizer"):
        latest = (
            db.query(AgentResult)
            .filter_by(agent_name=name)
            .order_by(AgentResult.id.desc())
            .first()
        )
        running_count = db.query(AgentResult).filter_by(agent_name=name, status="running").count()
        completed_count = db.query(AgentResult).filter_by(agent_name=name, status="completed").count()
        agent_stats[name] = {
            "latest_status": latest.status if latest else "idle",
            "running_count": running_count,
            "completed_count": completed_count,
        }

    ollama_status = OllamaService().get_status()

    return {
        "kpis": {
            "total_investigations": total_investigations,
            "total_files": total_files,
            "completed_investigations": completed,
            "pending_investigations": pending,
            "suspicious_findings": suspicious,
        },
        "media_counts": media_counts,
        "agent_activity": agent_stats,
        "recent_investigations": recent_list,
        "ollama": ollama_status,
    }


@router.get("/health")
def get_system_health(
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Return system configuration, binary availability, storage usage, and Ollama health."""
    cfg = get_settings()
    disk = shutil.disk_usage(str(cfg.storage_dir))

    def _dir_size(p: Path) -> int:
        if not p.exists():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    storage_stats = {
        "evidence_bytes": _dir_size(cfg.evidence_dir),
        "analysis_bytes": _dir_size(cfg.analysis_dir),
        "reports_bytes": _dir_size(cfg.reports_dir),
        "backups_bytes": _dir_size(cfg.backups_dir),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
    }

    return {
        "app_name": cfg.app_name,
        "app_env": cfg.app_env,
        "tools": {
            "ffmpeg": resolve_ffmpeg_executable(),
            "ffprobe": resolve_ffprobe_executable(),
            "exiftool": resolve_exiftool_executable(),
        },
        "config": {
            "max_upload_size_mb": cfg.max_upload_size_mb,
            "video_max_sampled_frames": cfg.video_max_sampled_frames,
            "agent_timeout_seconds": cfg.agent_timeout_seconds,
            "audio_agent_timeout_seconds": cfg.audio_agent_timeout_seconds,
            "max_audio_analysis_hours": cfg.max_audio_analysis_hours,
            "audio_transcription_max_seconds": cfg.audio_transcription_max_seconds,
            "agent_max_retries": cfg.agent_max_retries,
            "access_control_enabled": bool(cfg.api_access_token),
        },
        "storage": storage_stats,
        "ollama": OllamaService().get_status(),
    }


@router.post("/ollama/config")
def update_ollama_config(
    body: OllamaConfigRequest,
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Update active Ollama model/base URL in runtime settings and .env."""
    model_name = body.model.strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="Model name cannot be empty.")

    cfg = get_settings()
    cfg.ollama_model = model_name
    os.environ["OLLAMA_MODEL"] = model_name
    if body.base_url:
        clean_url = body.base_url.strip().rstrip("/")
        cfg.ollama_base_url = clean_url
        os.environ["OLLAMA_BASE_URL"] = clean_url

    # Persist into .env cleanly
    env_path = cfg.base_dir / ".env"
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
        updated = []
        seen_model = False
        seen_url = False
        for line in lines:
            if line.startswith("OLLAMA_MODEL="):
                updated.append(f"OLLAMA_MODEL={cfg.ollama_model}")
                seen_model = True
            elif line.startswith("OLLAMA_BASE_URL="):
                updated.append(f"OLLAMA_BASE_URL={cfg.ollama_base_url}")
                seen_url = True
            else:
                updated.append(line)
        if not seen_model:
            updated.append(f"OLLAMA_MODEL={cfg.ollama_model}")
        if not seen_url:
            updated.append(f"OLLAMA_BASE_URL={cfg.ollama_base_url}")
        env_path.write_text("\n".join(updated) + "\n", encoding="utf-8")

    return {"updated": True, "ollama": OllamaService().get_status()}


@router.post("/backup")
def backup_database(
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Trigger a consistent online SQLite database backup."""
    backup_path = create_database_backup()
    return {
        "backup_created": True,
        "filename": backup_path.name,
        "size_bytes": backup_path.stat().st_size,
    }
