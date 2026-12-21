"""Video/audio media processing service using OpenCV, FFmpeg/imageio-ffmpeg, and FFprobe/PyAV."""

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.config import get_settings
from backend.utils.logging_utils import get_logger


logger = get_logger(__name__)


def resolve_ffmpeg_executable() -> Optional[str]:
    """Return path to system ffmpeg or bundled imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def resolve_ffprobe_executable() -> Optional[str]:
    """Return path to system ffprobe if available."""
    return shutil.which("ffprobe")


def resolve_exiftool_executable() -> Optional[str]:
    """Return path to system exiftool if available."""
    found = shutil.which("exiftool")
    if found:
        return found
    for candidate in (
        Path.home() / "AppData" / "Local" / "Programs" / "ExifTool" / "ExifTool.exe",
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "exiftool.exe",
        Path("C:/Program Files/ExifTool/exiftool.exe"),
        Path("C:/Program Files (x86)/ExifTool/exiftool.exe"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def probe_media_streams(file_path: Path) -> Dict[str, Any]:
    """
    Extract container, video, and audio stream properties using FFprobe when present,
    falling back seamlessly to PyAV or OpenCV if system ffprobe is unavailable.
    """
    ffprobe = resolve_ffprobe_executable()
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(file_path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                data["_probe_backend"] = "ffprobe"
                return data
        except Exception as exc:
            logger.warning("ffprobe failed for %s: %s", file_path.name, exc)

    # Fallback 1: PyAV (bundles FFmpeg libraries directly in Python)
    try:
        import av

        with av.open(str(file_path)) as container:
            streams = []
            for stream in container.streams:
                s_info: Dict[str, Any] = {
                    "index": stream.index,
                    "codec_type": stream.type,
                    "codec_name": stream.codec_context.name if stream.codec_context else None,
                }
                if stream.type == "video":
                    s_info["width"] = stream.codec_context.width
                    s_info["height"] = stream.codec_context.height
                    s_info["avg_frame_rate"] = str(stream.average_rate) if stream.average_rate else None
                    s_info["pix_fmt"] = stream.codec_context.pix_fmt
                elif stream.type == "audio":
                    s_info["sample_rate"] = stream.codec_context.sample_rate
                    s_info["channels"] = stream.codec_context.channels
                streams.append(s_info)

            duration_sec = (
                float(container.duration / av.time_base)
                if container.duration is not None
                else None
            )
            return {
                "_probe_backend": "pyav",
                "format": {
                    "format_name": container.format.name,
                    "format_long_name": container.format.long_name,
                    "duration": str(duration_sec) if duration_sec is not None else None,
                    "bit_rate": str(container.bit_rate) if container.bit_rate else None,
                    "tags": dict(container.metadata or {}),
                },
                "streams": streams,
            }
    except Exception as exc:
        logger.warning("PyAV probe fallback failed for %s: %s", file_path.name, exc)

    return {"_probe_backend": "none", "format": {}, "streams": []}


def extract_audio_from_video(video_path: Path, output_wav_path: Path) -> Dict[str, Any]:
    """
    Extract audio track from video into 16kHz PCM WAV for forensic audio analysis.
    Uses FFmpeg (system or imageio-ffmpeg) first, then PyAV fallback.
    """
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = resolve_ffmpeg_executable()

    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(video_path),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "22050",
                    "-ac",
                    "1",
                    str(output_wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=get_settings().audio_agent_timeout_seconds,
                check=False,
            )
            if proc.returncode == 0 and output_wav_path.exists() and output_wav_path.stat().st_size > 44:
                return {"extracted": True, "backend": "ffmpeg", "audio_path": str(output_wav_path)}
        except Exception as exc:
            logger.warning("FFmpeg audio extraction failed: %s", exc)

    # PyAV fallback
    try:
        import av
        import soundfile as sf

        with av.open(str(video_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return {"extracted": False, "reason": "Video contains no audio stream."}
            resampler = av.AudioResampler(format="flt", layout="mono", rate=22050)
            samples_written = 0
            with sf.SoundFile(
                str(output_wav_path),
                mode="w",
                samplerate=22050,
                channels=1,
                format="WAV",
                subtype="PCM_16",
            ) as output:
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        samples = resampled.to_ndarray().reshape(-1)
                        output.write(samples)
                        samples_written += samples.size
                for resampled in resampler.resample(None):
                    samples = resampled.to_ndarray().reshape(-1)
                    output.write(samples)
                    samples_written += samples.size
            if samples_written == 0:
                return {"extracted": False, "reason": "Audio stream contained zero decodable samples."}
            return {"extracted": True, "backend": "pyav", "audio_path": str(output_wav_path)}
    except Exception as exc:
        return {"extracted": False, "reason": f"Audio extraction failed: {exc}"}


def sample_video_frames(
    video_path: Path,
    frames_dir: Path,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Validate a video using OpenCV, sample representative frames across the timeline,
    and save both analysis frames and thumbnails.
    """
    cfg = get_settings()
    target_count = max_frames or cfg.video_max_sampled_frames
    frames_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = frames_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"valid": False, "error": "Unable to decode video stream with OpenCV.", "frames": []}

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if total_frames <= 0:
            # Count sequentially if header omitted total frame count
            sequential_frames = []
            idx = 0
            while idx < 600:
                ok, frame = cap.read()
                if not ok:
                    break
                sequential_frames.append((idx, frame))
                idx += 1
            total_frames = len(sequential_frames)
            if total_frames == 0:
                return {"valid": False, "error": "Video has zero readable frames.", "frames": []}
            indices = np.linspace(0, total_frames - 1, min(target_count, total_frames), dtype=int).tolist()
            selected = [(i, sequential_frames[i][1]) for i in sorted(set(indices))]
        else:
            indices = np.linspace(0, max(0, total_frames - 1), min(target_count, total_frames), dtype=int).tolist()
            selected = []
            for frame_idx in sorted(set(indices)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    selected.append((int(frame_idx), frame))

        duration_sec = round(total_frames / fps, 3) if fps > 0 else None
        sampled_records: List[Dict[str, Any]] = []

        for frame_idx, frame in selected:
            timestamp_sec = round(frame_idx / fps, 3) if fps > 0 else None
            frame_filename = f"frame_{frame_idx:06d}.jpg"
            thumb_filename = f"thumb_{frame_idx:06d}.jpg"
            frame_path = frames_dir / frame_filename
            thumb_path = thumbs_dir / thumb_filename

            cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            h, w = frame.shape[:2]
            thumb_w = 320
            thumb_h = max(1, int(h * (thumb_w / max(w, 1))))
            thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(thumb_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            sampled_records.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_seconds": timestamp_sec,
                    "frame_path": str(frame_path),
                    "thumbnail_path": str(thumb_path),
                    "width": w,
                    "height": h,
                }
            )

        return {
            "valid": True,
            "fps": round(fps, 3) if fps else None,
            "total_frames": total_frames,
            "duration_seconds": duration_sec,
            "resolution": f"{width}x{height}",
            "width": width,
            "height": height,
            "frames": sampled_records,
        }
    finally:
        cap.release()
