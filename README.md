# TruthTrace AI

**A Multi-Agent Deepfake Detection and Digital Evidence Investigation Platform**

TruthTrace AI investigates suspicious images, videos, audio recordings, metadata, and online claims by coordinating five independent forensic agents and a local Ollama LLM—without claiming 100% accurate deepfake detection or using paid external AI APIs.

## Architecture

- **Agent 1 — Image Forensics Agent**: Error Level Analysis (ELA), spatial noise consistency, JPEG block-boundary checks, geometrically verified ORB repeated-feature candidates, perceptual hashes (`aHash`, `pHash`, `dHash`, `wHash`), and video frame sampling. These checks are triage signals, not a trained deepfake classifier.
- **Agent 2 — Audio Forensics Agent**: Bounded 30-second analysis windows for waveform/spectrogram generation, spectral metrics, clipping, abrupt-transition/noise-floor checks, and optional local Whisper transcription (limited to the configured short-clip duration). These are signal-level checks; no validated voice-deepfake classifier is bundled.
- **Agent 3 — Metadata Analysis Agent**: EXIF extraction (`ExifRead`, `Pillow`, optional `ExifTool`), container/codec probing (`FFprobe` / `PyAV`), timezone-aware timestamp comparison, and verification that the current SHA-256 matches the intake hash. Extraction warnings are reported separately from metadata inconsistencies.
- **Agent 4 — Source Verification Agent**: Safe public URL retrieval (`Requests` + `BeautifulSoup`), claim-keyword and sentence-level cue comparison, publication metadata, and perceptual-hash cross-checks. Cue labels are heuristic, not fact-check conclusions; redirect destinations are revalidated before fetching.
- **Agent 5 — Evidence Synthesizer Agent**: Uses local Ollama with strict JSON validation and an honest non-LLM fallback when Ollama is offline. The synthesizer receives structured text findings, not the original media, and does not directly inspect image pixels or listen to audio.
- **Multi-Agent Orchestrator**: Preserves immutable original evidence, runs primary agents concurrently with timeouts, tolerates partial agent failures, persists results in SQLite, and generates ReportLab PDF reports. Investigations are submitted to a SQLite-backed local worker queue and recover after an interrupted process using expiring job leases.

Uploads are limited to 100 MB by default. Audio analysis is limited to 4 hours by default and processes bounded windows; optional transcription is skipped for clips longer than 60 seconds. Tune `MAX_UPLOAD_SIZE_MB`, `MAX_AUDIO_ANALYSIS_HOURS`, and `AUDIO_TRANSCRIPTION_MAX_SECONDS` only after testing memory, disk, and processing time on the target machine. Audio signal analysis covers the full duration within its configured limit; video visual analysis remains sampled (8 frames by default), so short-lived visual edits can be missed.

The built-in SQLite worker is intended for a single local application process. Do not start multiple Uvicorn workers against the same SQLite database; a multi-process deployment should move job execution to a separately managed worker and queue service.

## Setup & Running

1. **Create virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   Copy `.env.example` to `.env` and adjust `OLLAMA_MODEL` / `OLLAMA_BASE_URL` if needed.

3. **Start Ollama (for local AI synthesis):**
   ```powershell
   ollama serve
   # Optional, only if no suitable model is already installed:
   ollama pull llama3.1:8b
   ```
   TruthTrace checks the models installed in your local Ollama. It uses the configured model when available; otherwise it automatically selects an installed recommended model, or another installed model if none of the recommendations are present. You can also choose a model from the installed-model list in **Settings**.

4. **Run TruthTrace AI:**
   ```powershell
   python run.py
   ```
   Open http://127.0.0.1:8000 in your browser.
   The local worker resumes queued or expired jobs on startup. If Ollama is slow, investigations still complete with an explicit non-LLM fallback; the detail page and PDF distinguish a model that was attempted from one that successfully produced the synthesis.

5. **Run Test Suite:**
   ```powershell
   pytest -v
   ```

## Disclaimer

> *TruthTrace AI is an investigative assistance platform. Its findings are based on available technical indicators and supporting information. Results are not conclusive proof of authenticity or manipulation and should not replace expert forensic examination.*
