"""Security, file validation, filename sanitization, and SSRF helpers."""

import hashlib
import ipaddress
import mimetypes
from pathlib import Path
import re
import socket
from typing import Optional, Tuple
from urllib.parse import urlparse

from fastapi import Header, HTTPException, status

from backend.config import get_settings


DISALLOWED_EXTENSIONS = {
    ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".vbs", ".js", ".msi",
    ".scr", ".com", ".pif", ".html", ".htm", ".svg", ".php", ".py", ".rb",
}


def sanitize_filename(filename: str) -> str:
    """Return a safe filename stripped of directory components and unsafe characters."""
    base = Path(filename or "evidence.bin").name
    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "evidence"
    safe_stem = safe_stem[:80]
    safe_ext = re.sub(r"[^a-z0-9.]", "", ext)[:12]
    return f"{safe_stem}{safe_ext}"


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Protect against path traversal by verifying target_path resolves inside base_dir."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid path: directory traversal rejected.",
        ) from exc
    return resolved_target


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_media_type_and_validate(filename: str, header_bytes: bytes) -> Tuple[str, str]:
    """
    Validate file extension and magic signature.
    Returns (media_type, mime_type). Raises HTTPException if invalid or unsafe.
    """
    cfg = get_settings()
    ext = Path(filename or "").suffix.lower()

    if not ext or ext in DISALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported or disallowed file extension '{ext or 'none'}'.",
        )

    if ext in cfg.allowed_image_extensions:
        expected_media = "image"
    elif ext in cfg.allowed_video_extensions:
        expected_media = "video"
    elif ext in cfg.allowed_audio_extensions:
        expected_media = "audio"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File extension '{ext}' is not a supported image, video, or audio format.",
        )

    if len(header_bytes) < 4:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty or too small to be valid media.",
        )

    # Magic byte checks (reject disguised executables / scripts / HTML)
    lowered = header_bytes[:128].lstrip().lower()
    if header_bytes.startswith(b"MZ") or lowered.startswith((b"<html", b"<!doctype", b"<script", b"<?php", b"#!")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content signature failed security validation.",
        )

    signature_ok = _verify_magic_bytes(expected_media, ext, header_bytes)
    if not signature_ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File header does not match expected {expected_media} format '{ext}'.",
        )

    guessed_mime, _ = mimetypes.guess_type(filename)
    fallback_mime = {
        "image": "image/octet-stream",
        "video": "video/octet-stream",
        "audio": "audio/octet-stream",
    }[expected_media]
    return expected_media, guessed_mime or fallback_mime


def _verify_magic_bytes(media_type: str, ext: str, head: bytes) -> bool:
    if media_type == "image":
        if ext in {".jpg", ".jpeg"}:
            return head.startswith(b"\xff\xd8\xff")
        if ext == ".png":
            return head.startswith(b"\x89PNG\r\n\x1a\n")
        if ext == ".webp":
            return head.startswith(b"RIFF") and head[8:12] == b"WEBP"
        if ext == ".bmp":
            return head.startswith(b"BM")
        if ext in {".tif", ".tiff"}:
            return head.startswith((b"II*\x00", b"MM\x00*"))
    elif media_type == "video":
        if ext in {".mp4", ".mov"}:
            return len(head) >= 12 and (head[4:8] == b"ftyp" or head[4:8] in {b"moov", b"mdat", b"wide", b"free"})
        if ext == ".avi":
            return head.startswith(b"RIFF") and head[8:12] == b"AVI "
        if ext in {".mkv", ".webm"}:
            return head.startswith(b"\x1a\x45\xdf\xa3")
    elif media_type == "audio":
        if ext == ".wav":
            return head.startswith(b"RIFF") and head[8:12] == b"WAVE"
        if ext == ".mp3":
            return head.startswith(b"ID3") or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
        if ext == ".flac":
            return head.startswith(b"fLaC")
        if ext == ".ogg":
            return head.startswith(b"OggS")
        if ext == ".m4a":
            return len(head) >= 8 and head[4:8] == b"ftyp"
        if ext == ".aac":
            return (head[0] == 0xFF and (head[1] & 0xF0) == 0xF0) or head.startswith(b"ADIF")
    return False


def is_safe_public_url(url: str) -> Tuple[bool, Optional[str]]:
    """
    Validate external HTTP/HTTPS URL and block loopback/private/link-local addresses (SSRF guard).
    """
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Malformed URL."

    if parsed.scheme not in {"http", "https"}:
        return False, "Only http and https URLs are permitted."
    if not parsed.hostname:
        return False, "URL is missing a hostname."

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return False, "Loopback addresses are blocked for security."

    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False, "Private or reserved IP addresses are blocked."
        return True, None
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            addr = info[4][0]
            ip_obj = ipaddress.ip_address(addr.split("%")[0])
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                return False, "Resolved address points to a private/local network."
    except socket.gaierror:
        # DNS may fail in offline/sandboxed environments; let HTTP fetch report unreachable cleanly
        return True, None

    return True, None


def verify_api_access(x_api_token: Optional[str] = Header(default=None)) -> str:
    """
    Optional API token access control.
    When API_ACCESS_TOKEN is unset (default local analyst mode), returns 'local_analyst'.
    When set, enforces matching X-API-Token header on protected endpoints.
    """
    cfg = get_settings()
    if cfg.api_access_token:
        if not x_api_token or x_api_token != cfg.api_access_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Valid X-API-Token header required.",
            )
    return "local_analyst"
