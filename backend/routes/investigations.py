"""Investigation API endpoints: upload, progress, results, artifacts, and PDF download."""

from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.db_models import (
    AgentResult,
    AuditLog,
    Evidence,
    Investigation,
    InvestigationReport,
    MetadataRecord,
    SourceRecord,
)
from backend.orchestrator.investigation_orchestrator import InvestigationOrchestrator
from backend.report_generator.pdf_report import generate_investigation_pdf
from backend.schemas.api_schemas import (
    AgentStatusDTO,
    EvidenceDTO,
    InvestigationCreateResponse,
    InvestigationDetailDTO,
)
from backend.services.evidence_service import log_audit_event, preserve_uploaded_evidence
from backend.utils.security import ensure_within_directory, verify_api_access


router = APIRouter(prefix="/api/investigations", tags=["investigations"])


def _run_orchestrator_background(investigation_id: str) -> None:
    orchestrator = InvestigationOrchestrator()
    orchestrator.run_investigation(investigation_id)


@router.post("", response_model=InvestigationCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_investigation(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(...),
    description: Optional[str] = Form(default=None),
    claims_text: Optional[str] = Form(default=None),
    urls_text: Optional[str] = Form(default=""),
    run_sync: bool = Form(default=False),
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
):
    """Upload suspicious media, preserve original evidence, and launch multi-agent investigation."""
    clean_title = (title or "").strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Investigation title is required.")

    urls = [line.strip() for line in (urls_text or "").replace(",", "\n").splitlines() if line.strip()]
    investigation_id = str(uuid.uuid4())

    # Create parent Investigation first with placeholder media_type updated right after validation
    inv = Investigation(
        id=investigation_id,
        title=clean_title[:200],
        description=(description or "").strip() or None,
        claims_text=(claims_text or "").strip() or None,
        submitted_urls=urls[:10],
        media_type="pending",
        status="pending",
        user_id=1,
    )
    db.add(inv)
    db.flush()

    try:
        evidence = await preserve_uploaded_evidence(db, file, investigation_id, actor=actor)
    except Exception:
        db.rollback()
        raise

    inv.media_type = evidence.media_type
    db.commit()

    orchestrator = InvestigationOrchestrator()
    orchestrator.initialize_agent_rows(investigation_id)

    if run_sync:
        orchestrator.run_investigation(investigation_id)
    else:
        background_tasks.add_task(_run_orchestrator_background, investigation_id)

    return InvestigationCreateResponse(
        investigation_id=investigation_id,
        evidence_id=evidence.id,
        status=inv.status,
        media_type=evidence.media_type,
        sha256_hash=evidence.sha256_hash,
        message="Evidence preserved with SHA-256 hash. Multi-agent investigation queued.",
    )


@router.get("")
def list_investigations(
    search: Optional[str] = Query(default=None),
    media_type: Optional[str] = Query(default=None),
    inv_status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """List and filter previous investigations."""
    query = db.query(Investigation)
    if media_type and media_type != "all":
        query = query.filter(Investigation.media_type == media_type)
    if inv_status and inv_status != "all":
        query = query.filter(Investigation.status == inv_status)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Investigation.title.ilike(term),
                Investigation.id.ilike(term),
                Investigation.description.ilike(term),
                Investigation.claims_text.ilike(term),
            )
        )

    total = query.count()
    items = (
        query.order_by(Investigation.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    results = []
    for inv in items:
        ev = db.query(Evidence).filter_by(investigation_id=inv.id).first()
        rep = (
            db.query(InvestigationReport)
            .filter_by(investigation_id=inv.id)
            .order_by(InvestigationReport.generated_at.desc())
            .first()
        )
        results.append(
            {
                "id": inv.id,
                "title": inv.title,
                "media_type": inv.media_type,
                "status": inv.status,
                "overall_assessment": inv.overall_assessment,
                "confidence_level": inv.confidence_level,
                "suspicious_indicator_count": inv.suspicious_indicator_count,
                "ai_synthesis_available": inv.ai_synthesis_available,
                "created_at": inv.created_at.isoformat(),
                "completed_at": inv.completed_at.isoformat() if inv.completed_at else None,
                "original_filename": ev.original_filename if ev else None,
                "sha256_hash": ev.sha256_hash if ev else None,
                "has_report": rep is not None,
            }
        )

    return {"total": total, "items": results}


@router.get("/{investigation_id}", response_model=InvestigationDetailDTO)
def get_investigation_detail(
    investigation_id: str,
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
):
    """Return full forensic details, artifacts, agent findings, metadata, sources, and custody logs."""
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    ev = db.query(Evidence).filter_by(investigation_id=investigation_id).first()
    agents = db.query(AgentResult).filter_by(investigation_id=investigation_id).all()
    meta_records = db.query(MetadataRecord).filter_by(investigation_id=investigation_id).all()
    source_records = db.query(SourceRecord).filter_by(investigation_id=investigation_id).all()
    reports = (
        db.query(InvestigationReport)
        .filter_by(investigation_id=investigation_id)
        .order_by(InvestigationReport.generated_at.desc())
        .all()
    )
    audits = (
        db.query(AuditLog)
        .filter_by(investigation_id=investigation_id)
        .order_by(AuditLog.created_at.desc())
        .all()
    )

    cfg = get_settings()
    analysis_root = (cfg.analysis_dir / investigation_id).resolve()

    def _convert_artifact_urls(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _convert_artifact_urls(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert_artifact_urls(v) for v in obj]
        if isinstance(obj, str) and obj:
            p = Path(obj)
            if p.is_absolute() or str(analysis_root) in obj:
                try:
                    rel = p.resolve().relative_to(analysis_root).as_posix()
                    return f"/api/investigations/{investigation_id}/artifacts/{rel}"
                except Exception:
                    return obj
        return obj

    agent_dtos: List[AgentStatusDTO] = []
    for a in agents:
        out_json = _convert_artifact_urls(a.output_json) if a.output_json else None
        agent_dtos.append(
            AgentStatusDTO(
                agent_name=a.agent_name,
                display_name=a.display_name,
                status=a.status,
                confidence_level=a.confidence_level,
                summary=a.summary,
                output_json=out_json,
                logs=a.logs or [],
                error_message=a.error_message,
                attempts=a.attempts,
                started_at=a.started_at,
                completed_at=a.completed_at,
                duration_ms=a.duration_ms,
            )
        )

    ev_dto = (
        EvidenceDTO(
            id=ev.id,
            investigation_id=ev.investigation_id,
            original_filename=ev.original_filename,
            stored_filename=ev.stored_filename,
            mime_type=ev.mime_type,
            media_type=ev.media_type,
            file_size_bytes=ev.file_size_bytes,
            sha256_hash=ev.sha256_hash,
            integrity_status=ev.integrity_status,
            last_verified_at=ev.last_verified_at,
            uploaded_at=ev.uploaded_at,
        )
        if ev
        else None
    )

    return InvestigationDetailDTO(
        id=inv.id,
        title=inv.title,
        description=inv.description,
        claims_text=inv.claims_text,
        submitted_urls=inv.submitted_urls or [],
        media_type=inv.media_type,
        status=inv.status,
        overall_assessment=inv.overall_assessment,
        confidence_level=inv.confidence_level,
        confidence_score=inv.confidence_score,
        suspicious_indicator_count=inv.suspicious_indicator_count,
        summary_text=inv.summary_text,
        synthesis_payload=inv.synthesis_payload,
        ai_synthesis_available=inv.ai_synthesis_available,
        ollama_model_used=inv.ollama_model_used,
        error_message=inv.error_message,
        created_at=inv.created_at,
        updated_at=inv.updated_at,
        completed_at=inv.completed_at,
        evidence=ev_dto,
        agents=agent_dtos,
        metadata_records=[
            {
                "file_format": m.file_format,
                "dimensions": m.dimensions,
                "duration_seconds": m.duration_seconds,
                "codec_info": m.codec_info,
                "exif_data": m.exif_data,
                "raw_metadata": m.raw_metadata,
                "inconsistencies": m.inconsistencies,
            }
            for m in meta_records
        ],
        source_records=[
            {
                "url": s.url,
                "domain": s.domain,
                "fetch_status": s.fetch_status,
                "http_status": s.http_status,
                "page_title": s.page_title,
                "published_date": s.published_date,
                "stance": s.stance,
                "reliability_note": s.reliability_note,
                "excerpt": s.excerpt,
                "matched_terms": s.matched_terms,
                "retrieved_at": s.retrieved_at.isoformat(),
            }
            for s in source_records
        ],
        reports=[
            {
                "id": r.id,
                "file_size_bytes": r.file_size_bytes,
                "sha256_hash": r.sha256_hash,
                "generated_at": r.generated_at.isoformat(),
            }
            for r in reports
        ],
        audit_logs=[
            {
                "event_type": l.event_type,
                "actor": l.actor,
                "details": l.details,
                "created_at": l.created_at.isoformat(),
            }
            for l in audits
        ],
    )


@router.get("/{investigation_id}/progress")
def get_investigation_progress(
    investigation_id: str,
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Lightweight live progress endpoint for dashboard polling."""
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    agents = db.query(AgentResult).filter_by(investigation_id=investigation_id).all()
    return {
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


@router.get("/{investigation_id}/media")
def stream_evidence_media(
    investigation_id: str,
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
):
    """Serve preserved evidence preview safely without executing content."""
    ev = db.query(Evidence).filter_by(investigation_id=investigation_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Evidence not found.")

    cfg = get_settings()
    target = ensure_within_directory(cfg.evidence_dir, Path(ev.stored_path))
    if not target.exists():
        raise HTTPException(status_code=404, detail="Preserved evidence file missing on disk.")

    log_audit_event(
        db,
        event_type="evidence_media_accessed",
        investigation_id=investigation_id,
        evidence_id=ev.id,
        actor=actor,
    )
    db.commit()
    return FileResponse(
        path=str(target),
        media_type=ev.mime_type,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/{investigation_id}/artifacts/{subpath:path}")
def get_analysis_artifact(
    investigation_id: str,
    subpath: str,
    _actor: str = Depends(verify_api_access),
):
    """Serve generated forensic visualizations (ELA, waveforms, spectrograms, video frames)."""
    cfg = get_settings()
    inv_analysis_dir = ensure_within_directory(cfg.analysis_dir, cfg.analysis_dir / investigation_id)
    artifact_path = ensure_within_directory(inv_analysis_dir, inv_analysis_dir / subpath)
    if not artifact_path.exists() or not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Analysis artifact not found.")
    return FileResponse(path=str(artifact_path), headers={"X-Content-Type-Options": "nosniff"})


@router.post("/{investigation_id}/report")
def regenerate_report(
    investigation_id: str,
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Generate a fresh PDF investigation report."""
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    rep = generate_investigation_pdf(db, investigation_id)
    log_audit_event(
        db,
        event_type="pdf_report_regenerated",
        investigation_id=investigation_id,
        actor=actor,
        details={"report_id": rep.id, "sha256": rep.sha256_hash},
    )
    db.commit()
    return {
        "report_id": rep.id,
        "sha256_hash": rep.sha256_hash,
        "file_size_bytes": rep.file_size_bytes,
    }


@router.get("/{investigation_id}/report/download")
def download_report(
    investigation_id: str,
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
):
    """Download the latest generated PDF report (auto-generates if none exists yet)."""
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    rep = (
        db.query(InvestigationReport)
        .filter_by(investigation_id=investigation_id)
        .order_by(InvestigationReport.generated_at.desc())
        .first()
    )
    if not rep or not Path(rep.file_path).exists():
        rep = generate_investigation_pdf(db, investigation_id)

    cfg = get_settings()
    report_path = ensure_within_directory(cfg.reports_dir, Path(rep.file_path))
    log_audit_event(
        db,
        event_type="pdf_report_downloaded",
        investigation_id=investigation_id,
        actor=actor,
        details={"report_id": rep.id},
    )
    db.commit()

    return FileResponse(
        path=str(report_path),
        media_type="application/pdf",
        filename=report_path.name,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post("/{investigation_id}/rerun")
def rerun_investigation(
    investigation_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
) -> Dict[str, str]:
    """Re-run all forensic agents on preserved evidence without altering original evidence."""
    inv = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    inv.status = "pending"
    for a in db.query(AgentResult).filter_by(investigation_id=investigation_id).all():
        a.status = "pending"
        a.error_message = None
    log_audit_event(
        db,
        event_type="investigation_rerun_requested",
        investigation_id=investigation_id,
        actor=actor,
    )
    db.commit()

    background_tasks.add_task(_run_orchestrator_background, investigation_id)
    return {"investigation_id": investigation_id, "status": "pending", "message": "Investigation re-queued."}
