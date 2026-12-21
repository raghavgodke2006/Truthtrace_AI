"""Tests for image, audio, metadata, and video processing forensic tools."""

from datetime import timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from backend.agents.audio_forensics import AudioForensicsAgent
from backend.agents.base import AgentContext
from backend.config import get_settings
from backend.agents.image_forensics import ImageForensicsAgent
from backend.agents.metadata_analysis import MetadataAnalysisAgent
from backend.forensic_tools.audio_tools import _attempt_local_transcription, analyze_audio_file
from backend.forensic_tools.image_tools import _detect_copy_move_orb, analyze_image_file
from backend.forensic_tools.metadata_tools import _try_parse_dt, extract_comprehensive_metadata
from backend.orchestrator.investigation_orchestrator import InvestigationOrchestrator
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
    assert res["measurements"]["quantization_table_count"] >= 1
    assert res["measurements"]["estimated_jpeg_quality"] is not None
    assert res["measurements"]["jpeg_ghost_best_quality"] in {60, 75, 85, 95}
    assert res["measurements"]["trailing_bytes_after_eof"] == 0
    assert Path(res["artifacts"]["ela_path"]).exists()
    assert Path(res["artifacts"]["lsb_path"]).exists()
    assert Path(res["artifacts"]["preview_path"]).exists()


def test_image_trailing_bytes_after_eof_flagged(tmp_path: Path):
    from io import BytesIO
    from PIL import Image

    jpeg_path = tmp_path / "trailing.jpg"
    jpeg_path.write_bytes(make_synthetic_jpeg_bytes() + b"HIDDEN_PAYLOAD_AFTER_EOI")
    res_jpg = analyze_image_file(jpeg_path, tmp_path / "jpg_out")
    assert res_jpg["measurements"]["trailing_bytes_after_eof"] == len(b"HIDDEN_PAYLOAD_AFTER_EOI")
    assert any(ind["type"] == "eof_trailing_data" for ind in res_jpg["indicators"])

    buf = BytesIO()
    Image.new("RGB", (64, 64), (10, 120, 200)).save(buf, format="PNG")
    png_path = tmp_path / "trailing.png"
    png_path.write_bytes(buf.getvalue() + b"PNG_SECRET")
    res_png = analyze_image_file(png_path, tmp_path / "png_out")
    assert res_png["measurements"]["trailing_bytes_after_eof"] == len(b"PNG_SECRET")
    assert any(ind["type"] == "eof_trailing_data" for ind in res_png["indicators"])


def test_metadata_embedded_thumbnail_mismatch(tmp_path: Path):
    from io import BytesIO
    from PIL import Image

    # Main image: horizontal gradient/stripes
    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[:80, :, 0] = 240
    arr[80:, :, 2] = 240
    main_path = tmp_path / "edited_main.jpg"
    Image.fromarray(arr, mode="RGB").save(main_path, format="JPEG", quality=92)

    # Distinct thumbnail: diagonal checkerboard
    t_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    t_arr[::8, ::8] = 255
    t_arr[:32, 32:, 1] = 255
    t_buf = BytesIO()
    Image.fromarray(t_arr, mode="RGB").save(t_buf, format="JPEG")

    with patch("backend.forensic_tools.metadata_tools.exifread.process_file", return_value={"JPEGThumbnail": t_buf.getvalue()}):
        meta = extract_comprehensive_metadata(main_path, "image", compute_sha256(main_path))

    assert meta["raw_metadata"]["thumbnail_present"] is True
    assert meta["raw_metadata"]["thumbnail_phash_distance"] >= 12
    assert any("Embedded EXIF thumbnail differs significantly" in msg for msg in meta["inconsistencies"])


def test_copy_move_detector_requires_geometrically_consistent_matches():
    blank = np.full((640, 640, 3), 235, dtype=np.uint8)
    negative, negative_overlay = _detect_copy_move_orb(blank)
    assert negative["candidate_clusters"] == 0
    assert negative_overlay is None

    rng = np.random.default_rng(13)
    copied_image = np.full((640, 640, 3), 235, dtype=np.uint8)
    source_patch = rng.integers(0, 256, (150, 150, 3), dtype=np.uint8)
    copied_image[70:220, 70:220] = source_patch
    copied_image[350:500, 370:520] = source_patch

    result, overlay = _detect_copy_move_orb(copied_image)
    assert result["candidate_clusters"] == 1
    assert result["geometric_inliers"] >= 8
    assert len(result["regions"]) == 2
    assert overlay is not None


def test_audio_forensics_pipeline(tmp_path: Path):
    wav_path = tmp_path / "test_audio.wav"
    wav_path.write_bytes(make_synthetic_wav_bytes())
    out_dir = tmp_path / "aud_out"

    with patch(
        "backend.forensic_tools.audio_tools._attempt_local_transcription",
        return_value={"available": False, "reason": "Not enabled in this test.", "text": None},
    ):
        res = analyze_audio_file(wav_path, out_dir)
    assert res["measurements"]["duration_seconds"] > 1.0
    assert res["measurements"]["sample_rate_hz"] == 16000
    assert Path(res["artifacts"]["waveform_path"]).exists()
    assert Path(res["artifacts"]["spectrogram_path"]).exists()
    metadata = extract_comprehensive_metadata(wav_path, "audio", compute_sha256(wav_path))
    assert metadata["duration_seconds"] > 1.0
    assert metadata["raw_metadata"]["sha256_matches_stored"] is True
    with patch(
        "backend.forensic_tools.audio_tools._attempt_local_transcription",
        return_value={"available": False, "reason": "Not enabled in this test.", "text": None},
    ):
        audio_result = AudioForensicsAgent().run(
            AgentContext(
                investigation_id="audio-agent-test",
                evidence_id="audio-evidence-test",
                media_type="audio",
                working_file_path=wav_path,
                analysis_dir=tmp_path / "agent_analysis",
                sha256_hash=compute_sha256(wav_path),
                title="Audio agent test",
            )
        )
    assert audio_result.status == "completed"
    assert audio_result.measurements["duration_seconds"] > 1.0


def test_audio_forensics_flags_controlled_segment_level_change(tmp_path: Path):
    sample_rate = 16000
    time_axis = np.arange(sample_rate * 4) / sample_rate
    amplitude = np.where(time_axis < 2, 0.03, 0.25)
    samples = amplitude * np.sin(2 * np.pi * 440 * time_axis)
    samples += np.random.default_rng(7).normal(0, 0.001, len(time_axis))
    wav_path = tmp_path / "piecewise_levels.wav"
    sf.write(wav_path, samples, sample_rate)

    with patch(
        "backend.forensic_tools.audio_tools._attempt_local_transcription",
        return_value={"available": False, "reason": "Not enabled in this test.", "text": None},
    ):
        result = analyze_audio_file(wav_path, tmp_path / "audio_analysis")

    indicator_types = {indicator["type"] for indicator in result["indicators"]}
    assert result["measurements"]["noise_floor_ratio"] > 2.8
    assert "noise_floor_shift" in indicator_types
    assert "abrupt_energy_transitions" in indicator_types


def test_audio_forensics_processes_long_recordings_in_bounded_windows(tmp_path: Path):
    sample_rate = 16000
    time_axis = np.arange(sample_rate * 31) / sample_rate
    wav_path = tmp_path / "long_audio.wav"
    sf.write(wav_path, 0.1 * np.sin(2 * np.pi * 440 * time_axis), sample_rate)

    with patch(
        "backend.forensic_tools.audio_tools._attempt_local_transcription",
        return_value={"available": False, "reason": "Not enabled in this test.", "text": None},
    ):
        result = analyze_audio_file(wav_path, tmp_path / "long_audio_analysis")

    assert result["measurements"]["duration_seconds"] == 31.0
    assert result["measurements"]["analysis_windows"] == 2
    assert result["measurements"]["analysis_window_seconds"] == 30


def test_optional_transcription_skips_clips_over_configured_limit():
    with patch("backend.forensic_tools.audio_tools._get_whisper_model") as get_model:
        result = _attempt_local_transcription(Path("unused.mp3"), duration_seconds=61)

    assert result["available"] is False
    assert "single-pass limit is 60s" in result["reason"]
    get_model.assert_not_called()


def test_audio_duration_limit_fails_with_explicit_reason(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "over_duration_limit.wav"
    wav_path.write_bytes(make_synthetic_wav_bytes(duration_sec=1.5))
    monkeypatch.setattr(get_settings(), "max_audio_analysis_hours", 1 / 3600)

    with pytest.raises(ValueError, match="exceeds the configured analysis limit"):
        analyze_audio_file(wav_path, tmp_path / "limited_analysis")


def test_video_over_audio_limit_skips_full_track_extraction(tmp_path: Path, monkeypatch):
    video_path = tmp_path / "long_video.mp4"
    video_path.write_bytes(b"test")
    ctx = AgentContext(
        investigation_id="long-video-limit",
        evidence_id="long-video-evidence",
        media_type="video",
        working_file_path=video_path,
        analysis_dir=tmp_path / "analysis",
        sha256_hash="0" * 64,
        title="Long video limit",
    )
    monkeypatch.setattr(
        "backend.orchestrator.investigation_orchestrator.probe_media_streams",
        lambda _: {"format": {"duration": "18000"}, "streams": []},
    )
    monkeypatch.setattr(
        "backend.orchestrator.investigation_orchestrator.sample_video_frames",
        lambda *_args, **_kwargs: {"valid": True, "frames": []},
    )
    monkeypatch.setattr(
        "backend.orchestrator.investigation_orchestrator.extract_audio_from_video",
        lambda *_args, **_kwargs: pytest.fail("A too-long video's complete audio track must not be extracted."),
    )

    InvestigationOrchestrator()._prepare_video_artifacts(ctx)

    assert ctx.video_audio_error is not None
    assert "configured 4.00-hour limit" in ctx.video_audio_error
    assert AudioForensicsAgent().run(ctx).status == "failed"


def test_metadata_extraction_missing_exif_is_not_tampering(tmp_path: Path):
    img_path = tmp_path / "no_exif.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    sha = compute_sha256(img_path)

    meta = extract_comprehensive_metadata(img_path, "image", sha)
    assert meta["dimensions"] == "240x180"
    assert meta["raw_metadata"]["sha256_hash"] == sha
    assert meta["raw_metadata"]["sha256_matches_stored"] is True
    assert meta["inconsistencies"] == []

    mismatched = extract_comprehensive_metadata(img_path, "image", "0" * 64)
    assert mismatched["raw_metadata"]["sha256_matches_stored"] is False
    assert any("SHA-256 mismatch" in item for item in mismatched["inconsistencies"])

    agent_result = MetadataAnalysisAgent().run(
        AgentContext(
            investigation_id="metadata-hash-test",
            evidence_id="evidence-hash-test",
            media_type="image",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis",
            sha256_hash="0" * 64,
            title="Hash mismatch test",
        )
    )
    assert agent_result.confidence_level == "elevated"
    assert agent_result.indicators[0]["type"] == "evidence_integrity_mismatch"


def test_metadata_parser_failures_are_reported_separately_from_inconsistencies(tmp_path: Path):
    damaged_image = tmp_path / "damaged.jpg"
    damaged_image.write_bytes(b"not an image")

    result = extract_comprehensive_metadata(
        damaged_image,
        "image",
        compute_sha256(damaged_image),
    )

    assert result["extraction_errors"]
    assert result["inconsistencies"] == []
    assert any("extraction warning" in item.lower() for item in result["observations"])


def test_iso_timestamp_timezone_is_preserved():
    parsed = _try_parse_dt("2026-12-19T13:00:00+05:30")
    assert parsed is not None
    assert parsed.astimezone(timezone.utc).isoformat() == "2026-12-19T07:30:00+00:00"
    exif_timestamp = _try_parse_dt("2026:12:19 13:00:00+05:30")
    assert exif_timestamp is not None
    assert exif_timestamp.astimezone(timezone.utc).isoformat() == "2026-12-19T07:30:00+00:00"
    local_timestamp = _try_parse_dt("2026:12:19 13:00:00")
    assert local_timestamp is not None
    assert local_timestamp.tzinfo is None


def test_video_frame_and_audio_extraction(tmp_path: Path):
    video_path = make_synthetic_mp4_path(tmp_path / "sample.mp4")
    frames_dir = tmp_path / "frames"
    frame_res = sample_video_frames(video_path, frames_dir, max_frames=4)
    assert frame_res["valid"] is True
    assert len(frame_res["frames"]) >= 2
    assert Path(frame_res["frames"][0]["thumbnail_path"]).exists()
    metadata = extract_comprehensive_metadata(video_path, "video", compute_sha256(video_path))
    assert metadata["duration_seconds"] > 0
    assert metadata["raw_metadata"]["sha256_matches_stored"] is True
    assert metadata["codec_info"]["streams"]

    if video_path.suffix == ".mp4":
        wav_out = tmp_path / "extracted.wav"
        with patch("backend.services.media_service.resolve_ffmpeg_executable", return_value=None):
            aud_res = extract_audio_from_video(video_path, wav_out)
        assert aud_res["extracted"] is True
        assert wav_out.exists()

        video_context = AgentContext(
            investigation_id="video-agent-test",
            evidence_id="video-evidence-test",
            media_type="video",
            working_file_path=video_path,
            analysis_dir=tmp_path / "video_analysis",
            sha256_hash=compute_sha256(video_path),
            title="Video agent test",
            sampled_frames=frame_res["frames"],
            extracted_audio_path=wav_out,
        )
        image_result = ImageForensicsAgent().run(video_context)
        with patch(
            "backend.forensic_tools.audio_tools._attempt_local_transcription",
            return_value={"available": False, "reason": "Not enabled in this test.", "text": None},
        ):
            audio_result = AudioForensicsAgent().run(video_context)
        assert image_result.status == "completed"
        assert image_result.measurements["frames_analyzed"] == len(frame_res["frames"])
        assert audio_result.status == "completed"
