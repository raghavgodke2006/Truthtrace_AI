# TruthTrace AI

**A Multi-Agent Deepfake Detection and Digital Evidence Investigation Platform**

TruthTrace AI investigates suspicious images, videos, audio recordings, metadata, and online claims by coordinating five independent forensic agents and a local Ollama LLM—without claiming 100% accurate deepfake detection or using paid external AI APIs.

## Architecture

- **Agent 1 — Image Forensics Agent**: Error Level Analysis (ELA), spatial noise consistency, JPEG block-boundary checks, ORB copy-move candidate detection, perceptual hashes (`aHash`, `pHash`, `dHash`, `wHash`), and video frame sampling.
- **Agent 2 — Audio Forensics Agent**: Waveform & spectrogram generation, spectral centroid/bandwidth/rolloff/flatness, clipping, abrupt transition (splicing indicator) detection, noise floor shift checks, and optional local Whisper transcription.
- **Agent 3 — Metadata Analysis Agent**: EXIF extraction (`ExifRead`, `Pillow`, optional `ExifTool`), container/codec probing (`FFprobe` / `PyAV`), timestamp consistency, and SHA-256 verification.
- **Agent 4 — Source Verification Agent**: Safe public URL retrieval (`Requests` + `BeautifulSoup`), claim keyword & stance comparison, publication metadata, and perceptual hash cross-checks.
- **Agent 5 — Evidence Synthesizer Agent**: Uses local Ollama (`llama3.1:8b`, `qwen2.5:7b`, or `gemma3:4b`) with strict JSON validation and an honest non-LLM fallback when Ollama is offline.
- **Multi-Agent Orchestrator**: Preserves immutable original evidence, runs primary agents concurrently with timeouts & retries, tolerates partial agent failures, persists results in SQLite, and generates ReportLab PDF reports.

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
   ollama pull llama3.1:8b
   ```

4. **Run TruthTrace AI:**
   ```powershell
   python run.py
   ```
   Open http://127.0.0.1:8000 in your browser.

5. **Run Test Suite:**
   ```powershell
   pytest -v
   ```

## Disclaimer

> *TruthTrace AI is an investigative assistance platform. Its findings are based on available technical indicators and supporting information. Results are not conclusive proof of authenticity or manipulation and should not replace expert forensic examination.*
