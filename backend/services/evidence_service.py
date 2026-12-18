"""Evidence preservation, hashing, and chain-of-custody audit service."""

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Dict, Optional
import uuid

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.models.db_models import AuditLog, Evidence
from backend.utils.security import (
    compute_sha256,
    detect_media_type_and_validate,
    ensure_within_directory,
    sanitize_filename,
)


def log_audit_event(
    db: Session,
    event_type: str,
    investigation_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    actor: str = "local_analyst",
    details: Optional[Dict[str, Any]] = None,
) -> AuditLog:
    """Append an immutable audit / chain-of-custody entry."""
    entry = AuditLog(
        investigation_id=investigation_id,
        evidence_id=evidence_id,
        event_type=event_type,
        actor=actor,
        details=details or {},
    )
    db.add(entry)
    db.flush()
    return entry


async def preserve_uploaded_evidence(
    db: Session,
    upload_file: UploadFile,
    investigation_id: str,
    actor: str = "local_analyst",
) -> Evidence:
    """
    Validate uploaded media, preserve an immutable original copy in storage/evidence/,
    create a separate analysis working copy, compute SHA-256, and record custody log.
    """
    cfg = get_settings()
    cfg.ensure_directories()

    raw_name = upload_file.filename or "evidence.bin"
    safe_name = sanitize_filename(raw_name)
    evidence_id = str(uuid.uuid4())
    stored_filename = f"{evidence_id}_{safe_name}"

    evidence_path = ensure_within_directory(cfg.evidence_dir, cfg.evidence_dir / stored_filename)
    temp_path = ensure_within_directory(cfg.temporary_dir, cfg.temporary_dir / f"tmp_{stored_filename}")

    total_bytes = 0
    header_bytes = bytearray()

    try:
        with temp_path.open("wb") as out_handle:
            while True:
                chunk = await upload_file.read(65536)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > cfg.max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed upload limit of {cfg.max_upload_size_mb} MB.",
                    )
                if len(header_bytes) < 64:
                    needed = 64 - len(header_bytes)
                    header_bytes.extend(chunk[:needed])
                out_handle.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        media_type, mime_type = detect_media_type_and_validate(safe_name, bytes(header_bytes))
        sha256_hex = compute_sha256(temp_path)

        # Move to immutable evidence vault and mark read-only
        shutil.move(str(temp_path), str(evidence_path))
        try:
            os.chmod(evidence_path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        except OSError:
            pass

        # Create separate analysis working copy so original evidence is never modified
        analysis_dir = ensure_within_directory(cfg.analysis_dir, cfg.analysis_dir / investigation_id)
        analysis_dir.mkdir(parents=True, exist_ok=True)
        analysis_copy_path = ensure_within_directory(analysis_dir, analysis_dir / f"working_{safe_name}")
        shutil.copy2(str(evidence_path), str(analysis_copy_path))
        try:
            os.chmod(analysis_copy_path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass

        evidence = Evidence(
            id=evidence_id,
            investigation_id=investigation_id,
            original_filename=raw_name[:255],
            stored_filename=stored_filename,
            stored_path=str(evidence_path),
            analysis_copy_path=str(analysis_copy_path),
            mime_type=mime_type,
            media_type=media_type,
            file_size_bytes=total_bytes,
            sha256_hash=sha256_hex,
            integrity_status="verified",
        )
        db.add(evidence)
        db.flush()

        log_audit_event(
            db,
            event_type="evidence_uploaded_and_preserved",
            investigation_id=investigation_id,
            evidence_id=evidence_id,
            actor=actor,
            details={
                "original_filename": raw_name,
                "stored_filename": stored_filename,
                "sha256": sha256_hex,
                "size_bytes": total_bytes,
                "media_type": media_type,
            },
        )
        return evidence
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def verify_evidence_integrity(
    db: Session,
    evidence: Evidence,
    actor: str = "local_analyst",
) -> Dict[str, Any]:
    """Recompute SHA-256 of the preserved original evidence and compare to stored hash."""
    path = Path(evidence.stored_path)
    now = datetime.now(timezone.utc)

    if not path.exists():
        evidence.integrity_status = "missing"
        evidence.last_verified_at = now
        log_audit_event(
            db,
            event_type="evidence_integrity_check_failed",
            investigation_id=evidence.investigation_id,
            evidence_id=evidence.id,
            actor=actor,
            details={"reason": "preserved_file_missing", "expected_sha256": evidence.sha256_hash},
        )
        db.flush()
        return {
            "evidence_id": evidence.id,
            "integrity_status": "missing",
            "expected_sha256": evidence.sha256_hash,
            "actual_sha256": None,
            "verified_at": now.isoformat(),
            "match": False,
        }

    actual_hash = compute_sha256(path)
    matches = actual_hash == evidence.sha256_hash
    evidence.integrity_status = "verified" if matches else "tampered"
    evidence.last_verified_at = now

    log_audit_event(
        db,
        event_type="evidence_integrity_verified" if matches else "evidence_integrity_mismatch",
        investigation_id=evidence.investigation_id,
        evidence_id=evidence.id,
        actor=actor,
        details={
            "expected_sha256": evidence.sha256_hash,
            "actual_sha256": actual_hash,
            "match": matches,
        },
    )
    db.flush()

    return {
        "evidence_id": evidence.id,
        "integrity_status": evidence.integrity_status,
        "expected_sha256": evidence.sha256_hash,
        "actual_sha256": actual_hash,
        "verified_at": now.isoformat(),
        "match": matches,
    }
