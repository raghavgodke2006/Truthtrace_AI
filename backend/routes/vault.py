"""Evidence Vault and Chain-of-Custody API endpoints."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.db_models import AuditLog, Evidence, Investigation, InvestigationReport
from backend.services.evidence_service import verify_evidence_integrity
from backend.utils.security import verify_api_access


router = APIRouter(prefix="/api/vault", tags=["vault"])


@router.get("")
def list_vault_evidence(
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """List preserved evidence items, hashes, integrity state, and associated reports."""
    items = db.query(Evidence).order_by(Evidence.uploaded_at.desc()).all()
    results: List[Dict[str, Any]] = []
    for ev in items:
        inv = db.query(Investigation).filter_by(id=ev.investigation_id).first()
        reports_count = db.query(InvestigationReport).filter_by(investigation_id=ev.investigation_id).count()
        results.append(
            {
                "evidence_id": ev.id,
                "investigation_id": ev.investigation_id,
                "investigation_title": inv.title if inv else "Unknown",
                "investigation_status": inv.status if inv else "unknown",
                "original_filename": ev.original_filename,
                "stored_filename": ev.stored_filename,
                "media_type": ev.media_type,
                "mime_type": ev.mime_type,
                "file_size_bytes": ev.file_size_bytes,
                "sha256_hash": ev.sha256_hash,
                "integrity_status": ev.integrity_status,
                "uploaded_at": ev.uploaded_at.isoformat(),
                "last_verified_at": ev.last_verified_at.isoformat(),
                "reports_count": reports_count,
            }
        )
    return {"total": len(results), "items": results}


@router.post("/{evidence_id}/verify")
def check_evidence_integrity(
    evidence_id: str,
    db: Session = Depends(get_db),
    actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Recompute SHA-256 of immutable evidence on disk and verify against stored hash."""
    ev = db.query(Evidence).filter_by(id=evidence_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Evidence item not found.")

    result = verify_evidence_integrity(db, ev, actor=actor)
    db.commit()
    return result


@router.get("/{evidence_id}/custody")
def get_custody_history(
    evidence_id: str,
    db: Session = Depends(get_db),
    _actor: str = Depends(verify_api_access),
) -> Dict[str, Any]:
    """Return chronological chain-of-custody audit events for an evidence item."""
    ev = db.query(Evidence).filter_by(id=evidence_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Evidence item not found.")

    logs = (
        db.query(AuditLog)
        .filter(
            (AuditLog.evidence_id == evidence_id)
            | (AuditLog.investigation_id == ev.investigation_id)
        )
        .order_by(AuditLog.created_at.asc())
        .all()
    )
    return {
        "evidence_id": ev.id,
        "investigation_id": ev.investigation_id,
        "sha256_hash": ev.sha256_hash,
        "events": [
            {
                "event_type": l.event_type,
                "actor": l.actor,
                "details": l.details,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ],
    }
