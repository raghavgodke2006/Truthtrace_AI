"""End-to-end API tests: image/audio/video upload, DB storage, PDF report, vault integrity, and UI pages."""

from pathlib import Path

from tests.conftest import make_synthetic_jpeg_bytes, make_synthetic_mp4_path, make_synthetic_wav_bytes


def test_image_upload_workflow_and_pdf_download(client):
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


def test_audio_and_video_uploads(client, tmp_path: Path):
    wav = make_synthetic_wav_bytes()
    aud_resp = client.post(
        "/api/investigations",
        files={"file": ("voice_clip.wav", wav, "audio/wav")},
        data={"title": "Audio Clip Case", "run_sync": "true"},
    )
    assert aud_resp.status_code == 201
    assert aud_resp.json()["media_type"] == "audio"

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


def test_reject_invalid_upload_via_api(client):
    resp = client.post(
        "/api/investigations",
        files={"file": ("payload.exe", b"MZ\x90\x00bad", "application/octet-stream")},
        data={"title": "Bad Upload"},
    )
    assert resp.status_code == 400


def test_ui_pages_render(client):
    for route in ("/", "/new", "/vault", "/history", "/settings"):
        r = client.get(route)
        assert r.status_code == 200
        assert "TruthTrace AI" in r.text
