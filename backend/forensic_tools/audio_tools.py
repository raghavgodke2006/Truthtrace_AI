"""Audio forensics analysis toolkit: waveform, spectrogram, splicing, noise floor, and spectral metrics."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def analyze_audio_file(audio_path: Path, output_dir: Path, prefix: str = "audio") -> Dict[str, Any]:
    """
    Perform non-destructive forensic signal analysis on an audio recording.
    Generates waveform and spectrogram visualizations and extracts frequency/temporal metrics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read native info when supported by soundfile, then load mono float signal via librosa
    native_sr = None
    channels = None
    try:
        info = sf.info(str(audio_path))
        native_sr = int(info.samplerate)
        channels = int(info.channels)
    except Exception:
        pass

    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    if y.size == 0:
        raise ValueError("Audio file contains zero samples.")

    duration = float(len(y) / sr)
    peak_amp = float(np.max(np.abs(y)))
    rms_series = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    rms_mean = float(np.mean(rms_series))
    rms_std = float(np.std(rms_series))
    clipping_ratio = float(np.mean(np.abs(y) >= 0.99))

    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
    spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))
    spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)[0]))

    # High-frequency vs low-frequency energy ratio
    stft_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    low_band = stft_mag[freqs <= 4000.0, :]
    high_band = stft_mag[freqs >= 7000.0, :]
    low_energy = float(np.mean(low_band)) if low_band.size else 0.0
    high_energy = float(np.mean(high_band)) if high_band.size else 0.0
    hf_ratio = float(high_energy / max(low_energy, 1e-6))

    # Silence & abrupt transition (possible splicing) checks
    non_silent_intervals = librosa.effects.split(y, top_db=35)
    silent_segments = max(0, len(non_silent_intervals) - 1)

    rms_deltas = np.abs(np.diff(rms_series)) if len(rms_series) > 1 else np.array([0.0])
    delta_threshold = float(np.mean(rms_deltas) + 4.0 * np.std(rms_deltas))
    abrupt_indices = np.where(rms_deltas > max(delta_threshold, 0.05))[0]
    hop_sec = 512.0 / sr
    abrupt_timestamps = [round(float(idx * hop_sec), 3) for idx in abrupt_indices[:15]]

    # Background noise floor consistency (compare quietest 20% of frames in first vs second half)
    mid = max(1, len(rms_series) // 2)
    first_half_floor = float(np.percentile(rms_series[:mid], 15)) if len(rms_series[:mid]) else 0.0
    second_half_floor = float(np.percentile(rms_series[mid:], 15)) if len(rms_series[mid:]) else 0.0
    noise_floor_ratio = float(
        max(first_half_floor, second_half_floor) / max(min(first_half_floor, second_half_floor), 1e-6)
    ) if min(first_half_floor, second_half_floor) > 1e-5 else 1.0

    # Visualizations: Waveform + Spectrogram
    waveform_path = output_dir / f"{prefix}_waveform.png"
    spectrogram_path = output_dir / f"{prefix}_spectrogram.png"
    _render_waveform(y, sr, waveform_path)
    _render_spectrogram(stft_mag, sr, spectrogram_path)

    # Optional local speech transcription (never fabricated)
    transcription_result = _attempt_local_transcription(audio_path)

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
        f"Audio duration: {duration:.2f} s at {sr} Hz (channels={channels or 1}).",
        f"RMS energy mean={rms_mean:.4f} (std={rms_std:.4f}), peak={peak_amp:.4f}, clipping_ratio={clipping_ratio:.4f}.",
        f"Spectral centroid={spectral_centroid:.1f} Hz, rolloff={spectral_rolloff:.1f} Hz, flatness={spectral_flatness:.4f}.",
        f"Non-silent segments={len(non_silent_intervals)}, abrupt transition points={len(abrupt_timestamps)}, noise floor ratio={noise_floor_ratio:.2f}.",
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
            "non_silent_segments": len(non_silent_intervals),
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


def _render_waveform(y: np.ndarray, sr: int, out_path: Path) -> None:
    times = np.linspace(0, len(y) / sr, num=len(y))
    # Downsample plotting points for speed on long clips
    step = max(1, len(y) // 8000)
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.plot(times[::step], y[::step], color="#06b6d4", linewidth=0.7)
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


def _render_spectrogram(stft_mag: np.ndarray, sr: int, out_path: Path) -> None:
    db = librosa.amplitude_to_db(stft_mag, ref=np.max)
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    img = librosa.display.specshow(db, sr=sr, hop_length=512, x_axis="time", y_axis="hz", cmap="magma", ax=ax)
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


def _attempt_local_transcription(audio_path: Path) -> Dict[str, Any]:
    """Use locally installed faster-whisper if available; never fabricate transcripts."""
    try:
        model = _get_whisper_model()
        # Pass 16kHz mono float32 array directly to avoid PyAV metadata_errors incompatibility
        y_16k, _ = librosa.load(str(audio_path), sr=16000, mono=True)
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
