"""Tests for security validation, path traversal guard, SHA-256 hashing, and vault integrity."""

import hashlib
from pathlib import Path
from fastapi import HTTPException
import pytest

from backend.utils.security import (
    compute_sha256,
    detect_media_type_and_validate,
    ensure_within_directory,
    is_safe_public_url,
    sanitize_filename,
)
from tests.conftest import make_synthetic_jpeg_bytes


def test_invalid_file_rejection():
    with pytest.raises(HTTPException):
        detect_media_type_and_validate("malware.exe", b"MZ\x90\x00\x03\x00")

    with pytest.raises(HTTPException):
        detect_media_type_and_validate("fake.jpg", b"<html><body>not an image</body></html>")

    with pytest.raises(HTTPException):
        detect_media_type_and_validate("empty.png", b"")


def test_valid_image_validation_and_sha256(tmp_path: Path):
    jpeg_bytes = make_synthetic_jpeg_bytes()
    media_type, mime_type = detect_media_type_and_validate("suspect.jpg", jpeg_bytes[:64])
    assert media_type == "image"
    assert "jpeg" in mime_type

    p = tmp_path / "sample.jpg"
    p.write_bytes(jpeg_bytes)
    assert compute_sha256(p) == hashlib.sha256(jpeg_bytes).hexdigest()


def test_path_traversal_and_filename_sanitization(tmp_path: Path):
    assert sanitize_filename("../../etc/passwd.jpg") == "passwd.jpg"
    base = tmp_path / "vault"
    base.mkdir()
    with pytest.raises(HTTPException):
        ensure_within_directory(base, base / ".." / "secret.txt")


def test_ssrf_url_guard():
    ok_local, _ = is_safe_public_url("http://127.0.0.1:11434/api/tags")
    assert ok_local is False
    ok_private, _ = is_safe_public_url("http://192.168.1.10/admin")
    assert ok_private is False
    ok_scheme, _ = is_safe_public_url("file:///etc/passwd")
    assert ok_scheme is False
