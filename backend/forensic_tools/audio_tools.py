"""Audio forensics analysis toolkit: waveform, spectrogram, splicing, noise floor, and spectral metrics."""

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Dict, List

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from backend.config import get_settings


ANALYSIS_SAMPLE_RATE = 22050
ANALYSIS_SEGMENT_SECONDS = 30
MAX_SPECTROGRAM_COLUMNS = 6000


def analyze_audio_file(audio_path: Path, output_dir: Path, prefix: str = "audio") -> Dict[str, Any]:
    """
    Perform non-destructive forensic signal analysis on an audio recording.
    Processes bounded windows so memory use does not scale with the full decoded recording.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    native_sr: int | None = None
    channels: int | None = None
    duration: float | None = None
    try:
        info = sf.info(str(audio_path))
        native_sr = int(info.samplerate)
        channels = int(info.channels)
        duration = float(info.duration)
    except Exception as exc:
        try:
            import av

            with av.open(str(audio_path)) as container:
                audio_stream = next((stream for stream in container.streams if stream.type == "audio"), None)
                if audio_stream is None:
                    raise ValueError("Audio file contains no audio stream.")
                native_sr = int(audio_stream.codec_context.sample_rate or ANALYSIS_SAMPLE_RATE)
                channels = int(audio_stream.codec_context.channels or 1)
                duration = (
                    float(container.duration / av.time_base)
                    if container.duration is not None
                    else None
                )
        except Exception as probe_exc:
            raise ValueError(f"Unable to determine audio stream duration: {probe_exc}") from exc

    if not duration or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Audio duration is unavailable or invalid.")
    max_duration = get_settings().max_audio_analysis_hours * 3600
    if duration > max_duration:
        raise ValueError(
            f"Audio duration ({duration / 3600:.2f} hours) exceeds the configured "
            f"analysis limit ({get_settings().max_audio_analysis_hours:.2f} hours)."
        )

    sr = min(native_sr or ANALYSIS_SAMPLE_RATE, ANALYSIS_SAMPLE_RATE)
    segment_seconds = ANALYSIS_SEGMENT_SECONDS
    expected_samples = int(duration * sr)
    plot_stride = max(1, math.ceil(expected_samples / 8000))
    plot_samples: List[np.ndarray] = []
    rms_chunks: List[np.ndarray] = []
    spectrogram_column_count = min(MAX_SPECTROGRAM_COLUMNS, max(1, math.ceil(duration)))
    spectrogram_bin_seconds = duration / spectrogram_column_count
    spectrogram = np.zeros((513, spectrogram_column_count), dtype=np.float32)
    spectrogram_counts = np.zeros(spectrogram_column_count, dtype=np.uint32)

    peak_amp = 0.0
    clipping_samples = 0
    sample_count = 0
    feature_weight = 0
    feature_totals = {
        "zero_crossing_rate": 0.0,
        "spectral_centroid": 0.0,
        "spectral_bandwidth": 0.0,
        "spectral_rolloff": 0.0,
        "spectral_flatness": 0.0,
        "low_energy": 0.0,
        "high_energy": 0.0,
    }
    non_silent_count = 0
    windows_processed = 0

    for offset in np.arange(0.0, duration, segment_seconds):
        segment_duration = min(segment_seconds, duration - float(offset))
        y, loaded_sr = librosa.load(
            str(audio_path),
            sr=sr,
            mono=True,
            offset=float(offset),
            duration=segment_duration,
        )
        if y.size == 0:
            continue
        windows_processed += 1
        sr = loaded_sr
        sample_count += int(y.size)
        peak_amp = max(peak_amp, float(np.max(np.abs(y))))
        clipping_samples += int(np.count_nonzero(np.abs(y) >= 0.99))

        padded_y = y if y.size >= 1024 else np.pad(y, (0, 1024 - y.size))
        rms_series = librosa.feature.rms(y=padded_y, frame_length=1024, hop_length=512)[0]
        rms_chunks.append(rms_series)
        non_silent = librosa.effects.split(y, top_db=35)
        non_silent_count += len(non_silent)
        if offset > 0 and len(non_silent) and non_silent[0][0] == 0:
            non_silent_count -= 1

        frame_weight = max(1, len(rms_series))
        feature_weight += frame_weight
        feature_totals["zero_crossing_rate"] += float(np.mean(librosa.feature.zero_crossing_rate(y=padded_y)[0])) * frame_weight
        feature_totals["spectral_centroid"] += float(
            np.mean(librosa.feature.spectral_centroid(y=padded_y, sr=sr)[0])
        ) * frame_weight
        feature_totals["spectral_bandwidth"] += float(
            np.mean(librosa.feature.spectral_bandwidth(y=padded_y, sr=sr)[0])
        ) * frame_weight
        feature_totals["spectral_rolloff"] += float(
            np.mean(librosa.feature.spectral_rolloff(y=padded_y, sr=sr)[0])
        ) * frame_weight
        feature_totals["spectral_flatness"] += float(np.mean(librosa.feature.spectral_flatness(y=padded_y)[0])) * frame_weight

        stft_mag = np.abs(librosa.stft(padded_y, n_fft=1024, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
        low_band = stft_mag[freqs <= 4000.0, :]
        high_band = stft_mag[freqs >= 7000.0, :]
        feature_totals["low_energy"] += float(np.mean(low_band)) * stft_mag.shape[1] if low_band.size else 0.0
        feature_totals["high_energy"] += float(np.mean(high_band)) * stft_mag.shape[1] if high_band.size else 0.0

        frame_times = float(offset) + np.arange(stft_mag.shape[1]) * 512.0 / sr
        column_indexes = np.minimum(
            (frame_times / spectrogram_bin_seconds).astype(np.int64),
            spectrogram_column_count - 1,
        )
        for column_index in np.unique(column_indexes):
            selected = stft_mag[:, column_indexes == column_index]
            spectrogram[:, column_index] += np.mean(selected, axis=1, dtype=np.float32)
            spectrogram_counts[column_index] += 1

        first_sample = (-int(float(offset) * sr)) % plot_stride
        plot_samples.append(y[first_sample::plot_stride].astype(np.float32, copy=False))

    if sample_count == 0 or not rms_chunks:
        raise ValueError("Audio file contains zero decodable samples.")

    rms_series = np.concatenate(rms_chunks)
    rms_mean = float(np.mean(rms_series))
    rms_std = float(np.std(rms_series))
    clipping_ratio = float(clipping_samples / sample_count)
    metric_divisor = max(1, feature_weight)
    zcr = feature_totals["zero_crossing_rate"] / metric_divisor
    spectral_centroid = feature_totals["spectral_centroid"] / metric_divisor
    spectral_bandwidth = feature_totals["spectral_bandwidth"] / metric_divisor
    spectral_rolloff = feature_totals["spectral_rolloff"] / metric_divisor
    spectral_flatness = feature_totals["spectral_flatness"] / metric_divisor
    low_energy = feature_totals["low_energy"] / metric_divisor
    high_energy = feature_totals["high_energy"] / metric_divisor
    hf_ratio = float(high_energy / max(low_energy, 1e-6))
    non_silent_segments = max(0, non_silent_count)
    silent_segments = max(0, non_silent_segments - 1)

    rms_deltas = np.abs(np.diff(rms_series)) if len(rms_series) > 1 else np.array([0.0])
    delta_threshold = float(np.mean(rms_deltas) + 4.0 * np.std(rms_deltas))
    abrupt_indices = np.where(rms_deltas > max(delta_threshold, 0.05))[0]
    hop_sec = 512.0 / sr
    abrupt_timestamps = [round(float(idx * hop_sec), 3) for idx in abrupt_indices[:15]]

    mid = max(1, len(rms_series) // 2)
    first_half_floor = float(np.percentile(rms_series[:mid], 15)) if len(rms_series[:mid]) else 0.0
    second_half_floor = float(np.percentile(rms_series[mid:], 15)) if len(rms_series[mid:]) else 0.0
    noise_floor_ratio = float(
        max(first_half_floor, second_half_floor) / max(min(first_half_floor, second_half_floor), 1e-6)
    ) if min(first_half_floor, second_half_floor) > 1e-5 else 1.0

    plot_y = np.concatenate(plot_samples)[:8000]
    spectrogram = np.divide(
        spectrogram,
        np.maximum(spectrogram_counts[np.newaxis, :], 1),
        dtype=np.float32,
    )
    waveform_path = output_dir / f"{prefix}_waveform.png"
    spectrogram_path = output_dir / f"{prefix}_spectrogram.png"
    _render_waveform(plot_y, sr, waveform_path, duration)
    _render_spectrogram(
        spectrogram,
        sr,
        spectrogram_path,
        hop_length=max(1, int(round(spectrogram_bin_seconds * sr))),
    )

    transcription_result = _attempt_local_transcription(audio_path, duration)

    indicators: List[Dict[str, Any]] = []
    if len(abrupt_timestamps) >= 3:
        indicators.append(
            {
                "type": "abrupt_energy_transitions",
                "severity": "moderate",
                "value": len(abrupt_timestamps),
                "timestamps_seconds": abrupt_timestamps,
                "description": (
                    f"Detected {len(abrupt_timestamps)} abrupt amplitude transitions (>4 sigma). "
                    "May reflect audio splicing, percussive transients, or unedited microphone clipping."
                ),
            }
        )

    if noise_floor_ratio > 2.8 and duration >= 1.0:
        indicators.append(
            {
                "type": "noise_floor_shift",
                "severity": "moderate",
                "value": round(noise_floor_ratio, 2),
                "description": (
                    "Background noise floor differs noticeably between the first and second halves of the recording. "
                    "Could indicate spliced segments recorded in different environments or automatic gain control."
                ),
            }
        )

    if clipping_ratio > 0.02:
        indicators.append(
            {
                "type": "digital_clipping",
                "severity": "low",
                "value": round(clipping_ratio, 4),
                "description": "Noticeable sample clipping observed, which can distort spectral harmonics.",
            }
        )

    if sr >= 16000 and hf_ratio < 0.015 and duration >= 0.8:
        indicators.append(
            {
                "type": "high_frequency_rolloff",
                "severity": "low",
                "value": round(hf_ratio, 5),
                "description": (
                    "Very low energy above 7 kHz relative to <=4 kHz. "
                    "Common in low-bitrate codecs, telephony audio, or certain neural vocoders (not proof of cloning)."
                ),
            }
        )

    observations = [
        f"Audio duration: {duration:.2f} s at {native_sr or sr} Hz (channels={channels or 1}).",
        f"RMS energy mean={rms_mean:.4f} (std={rms_std:.4f}), peak={peak_amp:.4f}, clipping_ratio={clipping_ratio:.4f}.",
        f"Spectral centroid={spectral_centroid:.1f} Hz, rolloff={spectral_rolloff:.1f} Hz, flatness={spectral_flatness:.4f}.",
        f"Non-silent segments={non_silent_segments}, abrupt transition points={len(abrupt_timestamps)}, noise floor ratio={noise_floor_ratio:.2f}.",
    ]

    limitations = [
        "Acoustic anomalies (abrupt transitions, noise-floor shifts, or high-frequency cutoffs) do NOT prove voice cloning or malicious splicing.",
        "Codec compression (MP3/AAC/Opus), microphone AGC, and room acoustics strongly affect spectral characteristics.",
        "No validated local neural deepfake voice classifier is bundled; findings represent signal-level forensic measurements only.",
    ]

    return {
        "measurements": {
            "duration_seconds": round(duration, 3),
            "sample_rate_hz": int(native_sr or sr),
            "channels": channels or 1,
            "analysis_windows": windows_processed,
            "analysis_window_seconds": segment_seconds,
            "rms_mean": round(rms_mean, 5),
            "rms_std": round(rms_std, 5),
            "peak_amplitude": round(peak_amp, 5),
            "clipping_ratio": round(clipping_ratio, 5),
            "zero_crossing_rate": round(zcr, 5),
            "spectral_centroid_hz": round(spectral_centroid, 2),
            "spectral_bandwidth_hz": round(spectral_bandwidth, 2),
            "spectral_rolloff_hz": round(spectral_rolloff, 2),
            "spectral_flatness": round(spectral_flatness, 5),
            "high_low_band_ratio": round(hf_ratio, 5),
            "non_silent_segments": non_silent_segments,
            "silent_gaps": silent_segments,
            "abrupt_transition_timestamps": abrupt_timestamps,
            "noise_floor_ratio": round(noise_floor_ratio, 3),
            "transcription": transcription_result,
        },
        "observations": observations,
        "indicators": indicators,
        "artifacts": {
            "waveform_path": str(waveform_path),
            "spectrogram_path": str(spectrogram_path),
        },
        "limitations": limitations,
    }


def _render_waveform(y: np.ndarray, sr: int, out_path: Path, duration: float) -> None:
    times = np.linspace(0, duration, num=len(y))
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.plot(times, y, color="#06b6d4", linewidth=0.7)
    ax.set_title("Audio Waveform", color="#e2e8f0", fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Amplitude", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_spectrogram(
    stft_mag: np.ndarray,
    sr: int,
    out_path: Path,
    hop_length: int = 512,
) -> None:
    db = librosa.amplitude_to_db(stft_mag, ref=np.max)
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    img = librosa.display.specshow(
        db,
        sr=sr,
        hop_length=hop_length,
        n_fft=1024,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=8)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94a3b8")
    ax.set_title("Log-Frequency Spectrogram", color="#e2e8f0", fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


@lru_cache(maxsize=1)
def _get_whisper_model():
    from faster_whisper import WhisperModel  # type: ignore

    return WhisperModel("tiny", device="cpu", compute_type="int8")


def _attempt_local_transcription(
    audio_path: Path,
    duration_seconds: float,
    max_duration_seconds: float | None = None,
) -> Dict[str, Any]:
    """Use locally installed faster-whisper if available; never fabricate transcripts."""
    if max_duration_seconds is None:
        max_duration_seconds = float(get_settings().audio_transcription_max_seconds)
    if duration_seconds > max_duration_seconds:
        return {
            "available": False,
            "reason": (
                f"Optional local transcription was skipped because the recording is "
                f"{duration_seconds:.1f}s; the configured single-pass limit is {max_duration_seconds:.0f}s."
            ),
            "text": None,
        }
    try:
        model = _get_whisper_model()
        y_16k, _ = librosa.load(
            str(audio_path),
            sr=16000,
            mono=True,
            duration=max_duration_seconds,
        )
        segments, info = model.transcribe(y_16k.astype(np.float32), beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return {
            "available": True,
            "backend": "faster-whisper (tiny)",
            "language": getattr(info, "language", None),
            "text": text,
        }
    except ImportError:
        pass
    except Exception as exc:
        return {"available": False, "reason": f"Local transcription failed: {exc}", "text": None}

    return {
        "available": False,
        "reason": "No local Whisper/speech-recognition model installed (optional).",
        "text": None,
    }
