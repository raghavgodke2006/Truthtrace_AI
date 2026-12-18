"""Pytest fixtures and synthetic forensic test media generators."""

from io import BytesIO
from pathlib import Path
import struct
import wave

import cv2
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import Base, engine, init_db
from backend.main import create_app


@pytest.fixture(autouse=True)
def isolated_test_storage(tmp_path: Path, monkeypatch):
    """Isolate database and storage folders per test session/function."""
    db_path = tmp_path / "test_truthtrace.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    # Clear cached settings & redirect storage directories cleanly
    get_settings.cache_clear()
    cfg = get_settings()
    storage = tmp_path / "storage"
    for sub in ("evidence", "analysis", "reports", "temporary", "backups"):
        (storage / sub).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cfg, "database_url", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setattr(type(cfg), "storage_dir", property(lambda self: storage))
    monkeypatch.setattr(type(cfg), "evidence_dir", property(lambda self: storage / "evidence"))
    monkeypatch.setattr(type(cfg), "analysis_dir", property(lambda self: storage / "analysis"))
    monkeypatch.setattr(type(cfg), "reports_dir", property(lambda self: storage / "reports"))
    monkeypatch.setattr(type(cfg), "temporary_dir", property(lambda self: storage / "temporary"))
    monkeypatch.setattr(type(cfg), "backups_dir", property(lambda self: storage / "backups"))

    # Rebind SQLAlchemy engine/SessionLocal for isolated DB
    import backend.database as db_mod
    from sqlalchemy.orm import sessionmaker

    test_engine = db_mod._build_engine(f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False))
    Base.metadata.create_all(bind=test_engine)
    init_db()
    yield tmp_path
    test_engine.dispose()
    get_settings.cache_clear()


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as c:
        yield c


def make_synthetic_jpeg_bytes(width: int = 240, height: int = 180) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(30, 210, width, dtype=np.uint8)
    arr[:, :, 1] = 85
    arr[40:120, 60:160, 2] = 220
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_synthetic_wav_bytes(duration_sec: float = 1.5, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    # Add an abrupt amplitude burst mid-way to exercise transition detection
    mid = len(signal) // 2
    signal[mid : mid + 400] *= 2.1
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")

    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def make_synthetic_mp4_path(out_path: Path, frames: int = 12, fps: int = 6) -> Path:
    """Create a real playable MP4 video with an embedded audio track via PyAV (or OpenCV fallback)."""
    try:
        import av

        with av.open(str(out_path), mode="w") as container:
            v_stream = container.add_stream("mpeg4", rate=fps)
            v_stream.width = 160
            v_stream.height = 120
            v_stream.pix_fmt = "yuv420p"

            a_stream = container.add_stream("aac", rate=16000)
            a_stream.layout = "mono"

            for i in range(frames):
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                img[:, :, 0] = (i * 20) % 255
                img[20:80, 30:120, 1] = 200
                v_frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for packet in v_stream.encode(v_frame):
                    container.mux(packet)

            for packet in v_stream.encode():
                container.mux(packet)

            # Encode ~1.5s of sine audio
            t = np.linspace(0, 1.5, 24000, endpoint=False)
            samples = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
            chunk = 1024
            for start in range(0, len(samples), chunk):
                seg = samples[start : start + chunk]
                if len(seg) < chunk:
                    seg = np.pad(seg, (0, chunk - len(seg)))
                a_frame = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="flt", layout="mono")
                a_frame.sample_rate = 16000
                for packet in a_stream.encode(a_frame):
                    container.mux(packet)
            for packet in a_stream.encode():
                container.mux(packet)
        return out_path
    except Exception:
        # OpenCV AVI fallback if PyAV muxing fails
        avi_path = out_path.with_suffix(".avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(avi_path), fourcc, fps, (160, 120))
        for i in range(frames):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            frame[:, :, 1] = (i * 25) % 255
            writer.write(frame)
        writer.release()
        return avi_path
