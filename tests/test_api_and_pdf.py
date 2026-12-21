"""End-to-end API tests: image/audio/video upload, DB storage, PDF report, vault integrity, and UI pages."""

from pathlib import Path
import time
from datetime import datetime, timedelta, timezone

from backend.database import session_scope
from backend.models.db_models import Investigation, InvestigationJob
from tests.conftest import make_synthetic_jpeg_bytes, make_synthetic_mp4_path, make_synthetic_wav_bytes


def test_image_upload_workflow_and_pdf_download(client, monkeypatch):
    monkeypatch.setattr(
        "backend.services.ollama_service.OllamaService.get_status",
        lambda self: {
            "connected": False,
            "model_available": False,
            "configured_model": "test-model",
            "active_model": "test-model",
            "installed_models": [],
            "cli_found": False,
            "recommended_models": [],
            "guidance": {},
            "error": "Disabled in tests.",
        },
    )
    jpeg = make_synthetic_jpeg_bytes()
    resp = client.post(
        "/api/investigations",
        files={"file": ("suspect_photo.jpg", jpeg, "image/jpeg")},
        data={
            "title": "Suspicious Image Case",
            "description": "Testing full image pipeline",
            "claims_text": "Claimed original press photo",
            "urls_text": "",
            "run_sync": "true",
        },
    )
    assert resp.status_code == 201
    payload = resp.json()
    inv_id = payload["investigation_id"]
    ev_id = payload["evidence_id"]
    assert payload["media_type"] == "image"
    assert len(payload["sha256_hash"]) == 64

    # Detail endpoint
    detail = client.get(f"/api/investigations/{inv_id}")
    assert detail.status_code == 200
    d_json = detail.json()
    assert d_json["status"] in {"completed", "partially_completed"}
    assert len(d_json["agents"]) == 5
    assert len(d_json["reports"]) >= 1
    metadata_agent = next(a for a in d_json["agents"] if a["agent_name"] == "metadata_analysis")
    assert metadata_agent["status"] == "completed"
    assert metadata_agent["output_json"]["measurements"]["raw_metadata"]["sha256_matches_stored"] is True
    assert len(d_json["metadata_records"]) == 1
    assert d_json["metadata_records"][0]["file_format"] == "JPEG"

    # PDF download
    pdf_resp = client.get(f"/api/investigations/{inv_id}/report/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")

    # Vault integrity check
    verify_resp = client.post(f"/api/vault/{ev_id}/verify")
    assert verify_resp.status_code == 200
    assert verify_resp.json()["match"] is True
    assert verify_resp.json()["integrity_status"] == "verified"

    # Tamper detection check: alter evidence file and verify mismatch
    vault_list = client.get("/api/vault").json()
    assert vault_list["total"] == 1
    from backend.config import get_settings
    cfg = get_settings()
    stored_files = list(cfg.evidence_dir.glob(f"{ev_id}_*"))
    assert len(stored_files) == 1
    stored_files[0].chmod(0o644)
    stored_files[0].write_bytes(b"tampered-bytes")

    tamper_resp = client.post(f"/api/vault/{ev_id}/verify")
    assert tamper_resp.status_code == 200
    assert tamper_resp.json()["match"] is False
    assert tamper_resp.json()["integrity_status"] == "tampered"


def test_audio_and_video_uploads(client, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "backend.services.ollama_service.OllamaService.get_status",
        lambda self: {
            "connected": False,
            "model_available": False,
            "configured_model": "test-model",
            "active_model": "test-model",
            "installed_models": [],
            "cli_found": False,
            "recommended_models": [],
            "guidance": {},
            "error": "Disabled in tests.",
        },
    )
    monkeypatch.setattr(
        "backend.forensic_tools.audio_tools._attempt_local_transcription",
        lambda *_: {"available": False, "reason": "Not enabled in this test.", "text": None},
    )
    wav = make_synthetic_wav_bytes()
    aud_resp = client.post(
        "/api/investigations",
        files={"file": ("voice_clip.wav", wav, "audio/wav")},
        data={"title": "Audio Clip Case", "run_sync": "true"},
    )
    assert aud_resp.status_code == 201
    assert aud_resp.json()["media_type"] == "audio"
    aud_detail = client.get(f"/api/investigations/{aud_resp.json()['investigation_id']}").json()
    aud_meta_agent = next(a for a in aud_detail["agents"] if a["agent_name"] == "metadata_analysis")
    assert aud_meta_agent["status"] == "completed"
    assert aud_meta_agent["output_json"]["measurements"]["raw_metadata"]["sha256_matches_stored"] is True
    assert len(aud_detail["metadata_records"]) == 1
    assert aud_detail["metadata_records"][0]["codec_info"]["streams"]

    vid_path = make_synthetic_mp4_path(tmp_path / "clip.mp4")
    vid_bytes = vid_path.read_bytes()
    mime = "video/mp4" if vid_path.suffix == ".mp4" else "video/x-msvideo"
    vid_resp = client.post(
        "/api/investigations",
        files={"file": (vid_path.name, vid_bytes, mime)},
        data={"title": "Video Clip Case", "run_sync": "true"},
    )
    assert vid_resp.status_code == 201
    assert vid_resp.json()["media_type"] == "video"
    vid_detail = client.get(f"/api/investigations/{vid_resp.json()['investigation_id']}").json()
    vid_meta_agent = next(a for a in vid_detail["agents"] if a["agent_name"] == "metadata_analysis")
    assert vid_meta_agent["status"] == "completed"
    assert vid_meta_agent["output_json"]["measurements"]["raw_metadata"]["sha256_matches_stored"] is True
    assert len(vid_detail["metadata_records"]) == 1
    assert vid_detail["metadata_records"][0]["codec_info"]["streams"]


def test_reject_invalid_upload_via_api(client):
    resp = client.post(
        "/api/investigations",
        files={"file": ("payload.exe", b"MZ\x90\x00bad", "application/octet-stream")},
        data={"title": "Bad Upload"},
    )
    assert resp.status_code == 400


def test_upload_limit_returns_clear_413_response(client, monkeypatch):
    from backend.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_size_mb", 1)
    resp = client.post(
        "/api/investigations",
        files={"file": ("large.mp3", b"A" * (1024 * 1024 + 1), "audio/mpeg")},
        data={"title": "Over-limit upload"},
    )

    assert resp.status_code == 413
    assert "maximum allowed upload limit of 1 MB" in resp.json()["detail"]


def test_queued_upload_is_processed_by_persistent_worker(client, monkeypatch):
    class CompletingOrchestrator:
        def run_investigation(self, investigation_id):
            with session_scope() as db:
                investigation = db.query(Investigation).filter_by(id=investigation_id).one()
                investigation.status = "completed"

    monkeypatch.setattr(
        "backend.services.investigation_queue.InvestigationOrchestrator",
        CompletingOrchestrator,
    )
    resp = client.post(
        "/api/investigations",
        files={"file": ("queued.jpg", make_synthetic_jpeg_bytes(), "image/jpeg")},
        data={"title": "Queued Investigation"},
    )
    assert resp.status_code == 201
    investigation_id = resp.json()["investigation_id"]

    deadline = time.monotonic() + 5
    detail = None
    while time.monotonic() < deadline:
        detail_response = client.get(f"/api/investigations/{investigation_id}")
        assert detail_response.status_code == 200
        detail = detail_response.json()
        if detail["job_status"] == "completed":
            break
        time.sleep(0.05)

    assert detail is not None
    assert detail["job_status"] == "completed"
    assert detail["status"] == "completed"


def test_persistent_worker_reclaims_expired_job_lease():
    from backend.services.investigation_queue import InvestigationJobWorker

    investigation_id = "expired-job-test"
    now = datetime.now(timezone.utc)
    with session_scope() as db:
        db.add(
            Investigation(
                id=investigation_id,
                title="Interrupted queued investigation",
                media_type="audio",
                status="running",
            )
        )
        db.add(
            InvestigationJob(
                investigation_id=investigation_id,
                status="running",
                attempt_count=1,
                lease_owner="stopped-worker",
                lease_expires_at=now - timedelta(seconds=1),
                created_at=now - timedelta(minutes=2),
            )
        )

    worker = InvestigationJobWorker()
    job_id = worker._claim_next()
    assert job_id is not None
    with session_scope() as db:
        job = db.query(InvestigationJob).filter_by(id=job_id).one()
        investigation = db.query(Investigation).filter_by(id=investigation_id).one()
        assert job.status == "running"
        assert job.lease_owner == worker.worker_id
        assert job.attempt_count == 2
        assert investigation.status == "pending"


def test_worker_queues_interrupted_pre_queue_investigation():
    from backend.services.investigation_queue import InvestigationJobWorker

    investigation_id = "legacy-running-investigation"
    with session_scope() as db:
        db.add(
            Investigation(
                id=investigation_id,
                title="Legacy interrupted investigation",
                media_type="audio",
                status="running",
            )
        )

    InvestigationJobWorker._recover_untracked_investigations()
    with session_scope() as db:
        investigation = db.query(Investigation).filter_by(id=investigation_id).one()
        job = db.query(InvestigationJob).filter_by(investigation_id=investigation_id).one()
        assert investigation.status == "pending"
        assert job.status == "queued"


def test_ui_pages_render(client):
    for route in ("/", "/new", "/vault", "/history", "/settings"):
        r = client.get(route)
        assert r.status_code == 200
        assert "TruthTrace AI" in r.text


def test_database_backup_endpoint(client):
    from backend.config import get_settings

    resp = client.post("/api/system/backup")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["backup_created"] is True
    assert payload["size_bytes"] > 0
    backup_file = get_settings().backups_dir / payload["filename"]
    assert backup_file.exists()


def test_windows_disconnect_filter_ignores_proactor_10054_only(monkeypatch):
    import asyncio
    import sys
    from unittest.mock import MagicMock
    from backend.main import _install_windows_disconnect_filter

    fake_loop = MagicMock()
    fake_loop.get_exception_handler.return_value = None
    captured = {}
    fake_loop.set_exception_handler.side_effect = lambda fn: captured.setdefault("handler", fn)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: fake_loop)

    _install_windows_disconnect_filter()
    handler = captured["handler"]

    err_10054 = ConnectionResetError("reset")
    err_10054.winerror = 10054
    handler(
        fake_loop,
        {
            "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
            "exception": err_10054,
        },
    )
    fake_loop.default_exception_handler.assert_not_called()

    other_err = RuntimeError("real error")
    handler(fake_loop, {"message": "Other error", "exception": other_err})
    fake_loop.default_exception_handler.assert_called_once()
