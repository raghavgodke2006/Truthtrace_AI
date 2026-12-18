"""Tests for image, audio, metadata, and video processing forensic tools."""

from pathlib import Path

from backend.forensic_tools.audio_tools import analyze_audio_file
from backend.forensic_tools.image_tools import analyze_image_file
from backend.forensic_tools.metadata_tools import extract_comprehensive_metadata
from backend.services.media_service import extract_audio_from_video, sample_video_frames
from backend.utils.security import compute_sha256
from tests.conftest import make_synthetic_jpeg_bytes, make_synthetic_mp4_path, make_synthetic_wav_bytes


def test_image_forensics_pipeline(tmp_path: Path):
    img_path = tmp_path / "test_img.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    out_dir = tmp_path / "img_out"

    res = analyze_image_file(img_path, out_dir)
    assert res["measurements"]["width"] == 240
    assert res["measurements"]["height"] == 180
    assert "phash" in res["measurements"]["hashes"]
    assert Path(res["artifacts"]["ela_path"]).exists()
    assert Path(res["artifacts"]["preview_path"]).exists()


def test_audio_forensics_pipeline(tmp_path: Path):
    wav_path = tmp_path / "test_audio.wav"
    wav_path.write_bytes(make_synthetic_wav_bytes())
    out_dir = tmp_path / "aud_out"

    res = analyze_audio_file(wav_path, out_dir)
    assert res["measurements"]["duration_seconds"] > 1.0
    assert res["measurements"]["sample_rate_hz"] == 16000
    assert Path(res["artifacts"]["waveform_path"]).exists()
    assert Path(res["artifacts"]["spectrogram_path"]).exists()


def test_metadata_extraction_missing_exif_is_not_tampering(tmp_path: Path):
    img_path = tmp_path / "no_exif.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    sha = compute_sha256(img_path)

    meta = extract_comprehensive_metadata(img_path, "image", sha)
    assert meta["dimensions"] == "240x180"
    assert meta["raw_metadata"]["sha256_hash"] == sha
    assert meta["inconsistencies"] == []


def test_video_frame_and_audio_extraction(tmp_path: Path):
    video_path = make_synthetic_mp4_path(tmp_path / "sample.mp4")
    frames_dir = tmp_path / "frames"
    frame_res = sample_video_frames(video_path, frames_dir, max_frames=4)
    assert frame_res["valid"] is True
    assert len(frame_res["frames"]) >= 2
    assert Path(frame_res["frames"][0]["thumbnail_path"]).exists()

    if video_path.suffix == ".mp4":
        wav_out = tmp_path / "extracted.wav"
        aud_res = extract_audio_from_video(video_path, wav_out)
        assert aud_res["extracted"] is True
        assert wav_out.exists()
