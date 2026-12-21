# TruthTrace AI – Media Authenticity Verification and Digital Forensic Investigation System

**Complete Project Reference, Architecture Diagrams, Module Mechanics, Database Schema, APIs, & User Guide**

---

## 1. Executive Summary & Core Philosophy

**TruthTrace AI** is a local-first, multi-module digital evidence investigation and media forensics triage platform. It analyzes suspicious **images**, **videos**, **audio recordings**, **file metadata**, and **online claims** by coordinating five independent forensic modules and a local **Ollama** large language model (LLM)—without using paid external AI APIs or claiming 100% conclusive authenticity verdicts.

### Key Principles
1. **Non-Destructive Evidence Preservation:** Original uploaded files are hashed (`SHA-256`), moved to an immutable vault (`storage/evidence/`), and marked read-only. Every forensic check runs on a separate working copy (`storage/analysis/`).
2. **Honest Investigative Triage:** Pixel, acoustic, metadata, and text-cue checks produce **non-conclusive technical indicators** to guide human investigators, not definitive legal proof of manipulation.
3. **Local Privacy:** All visual/audio signal processing, optional local speech transcription (`faster-whisper`), and LLM reasoning (`Ollama`) run locally on the analyst's machine.
4. **Resilient Background Processing:** Investigations run asynchronously via a persistent SQLite-backed job queue (`InvestigationJobWorker`) with lease heartbeats so interrupted jobs automatically recover on startup.

---

## 2. Project Report Diagrams (Mermaid)

> Copy any diagram below into a Mermaid renderer (GitHub, VS Code, Mermaid Live Editor, Draw.io) to export PNG/SVG figures for your project report.

### 2.1 High-Level System Architecture Diagram

```mermaid
flowchart TD
    User["Investigator / Browser UI (Jinja2 + Chart.js + WebSocket)"]
    API["FastAPI Web Server (REST API + WebSocket Stream + Security Middleware)"]
    Vault["Digital Evidence Vault (Immutable Read-Only Storage + SHA-256)"]
    DB["SQLite Database (9 Tables + WAL Mode)"]
    Queue["Local Background Job Worker (Leased Queue + Crash Recovery)"]
    Pre["Video Preprocessing (PyAV / FFprobe + OpenCV Frame Sampler + FFmpeg/PyAV Audio)"]

    subgraph Pipeline["Multi-Module Forensic Pipeline"]
        M1["Module 1: Image Forensics (ELA, JPEG Ghost, Noise, ORB/AKAZE, EOF, LSB)"]
        M2["Module 2: Audio Forensics (30s Windows, Waveform, Spectrogram, Splicing, Whisper)"]
        M3["Module 3: Metadata Analysis (EXIF, Thumbnail pHash, Codecs, Timestamps, SHA-256)"]
        M4["Module 4: Source Verification (SSRF-Safe URL Fetch, Cue Stance, pHash Match)"]
        M5["Module 5: Evidence Synthesizer (Local Ollama LLM + Strict Alignment + Fallback)"]
    end

    Ollama["Local Ollama Server (e.g., qwen3.5:2b / llama3.1:8b)"]
    PDF["ReportLab PDF Forensic Report Generator"]

    User -->|Upload Media & Claims| API
    API -->|Store Read-Only Original + Hash| Vault
    API -->|Create Investigation & Job| DB
    Queue -->|Claim Queued Job| DB
    Queue -->|Start Orchestration| Pre
    Pre -->|Stage 1 Parallel Execution| M1
    Pre -->|Stage 1 Parallel Execution| M2
    Pre -->|Stage 1 Parallel Execution| M3
    M1 -->|Stage 2 Visual pHash| M4
    M2 --> M5
    M3 --> M5
    M4 --> M5
    M5 -->|Compact JSON Bundle| Ollama
    Ollama -->|Validated JSON| M5
    M5 -->|Persist Assessment & Findings| DB
    M5 -->|Generate Report| PDF
    PDF -->|Save PDF Metadata| DB
    API -->|Live Progress & Results| User
```

### 2.2 End-to-End Investigation Sequence Diagram

```mermaid
sequenceDiagram
    actor Analyst as Forensic Analyst
    participant UI as Web Workspace
    participant API as FastAPI Server
    participant Vault as Evidence Vault
    participant Worker as Job Worker & Orchestrator
    participant Modules as Forensic Modules (1-4)
    participant Synth as Evidence Synthesizer & Ollama
    participant PDF as PDF Generator

    Analyst->>UI: Upload media, claims, and URLs
    UI->>API: POST /api/investigations
    API->>Vault: Validate magic bytes, compute SHA-256, lock read-only copy
    Vault-->>API: Return Evidence record + working copy
    API-->>UI: 201 Created (investigation_id)
    UI->>API: Connect WebSocket /ws/investigations/{id}

    Worker->>Modules: Stage 1 (Image, Audio, Metadata in parallel)
    Modules-->>Worker: Structured JSON outputs + visualizations
    Worker->>Modules: Stage 2 (Source Verification with visual pHash)
    Modules-->>Worker: Source records + cue labels
    Worker->>Synth: Stage 3 (Compact text bundle, no raw media)
    Synth-->>Worker: Validated & indicator-aligned assessment
    Worker->>PDF: Generate multi-page forensic PDF report
    API-->>UI: Push live completion snapshot
    Analyst->>UI: Inspect tabs, verify SHA-256, or download PDF
```

### 2.3 Media-Type Routing & Pipeline Flowchart

```mermaid
flowchart LR
    Start(["Uploaded Evidence File"]) --> Validate{"Extension & Magic-Byte Check"}
    Validate -->|Invalid / Disallowed / >100MB| Reject["Reject Upload (HTTP 400 / 413)"]
    Validate -->|Valid| Hash["Compute SHA-256 & Save Read-Only Original"]
    Hash --> MediaType{"Media Type?"}

    MediaType -->|Image| ImgMod["Image Forensics + Metadata"]
    MediaType -->|Audio| AudMod["Audio Forensics + Metadata"]
    MediaType -->|Video| VidPre["Sample 8 Frames + Extract 22.05kHz WAV + Probe Streams"]
    VidPre --> VidMods["Image (per frame + temporal) + Audio (if stream exists) + Metadata"]

    ImgMod --> SrcCheck["Source Verification (if URLs/Claims supplied)"]
    AudMod --> SrcCheck
    VidMods --> SrcCheck

    SrcCheck --> Synth["Evidence Synthesizer (Ollama or Deterministic Fallback)"]
    Synth --> Align["Strict Assessment Alignment (0 -> low, 1-3 -> moderate, >=4/elevated -> elevated)"]
    Align --> Report["Generate ReportLab PDF + Save Custody Audit Log"]
    Report --> Done(["Investigation Completed / Partially Completed"])
```

### 2.4 Investigation & Job Queue State Diagram

```mermaid
stateDiagram-v2
    [*] --> queued : Evidence uploaded or Run clicked
    queued --> running : Worker claims job with 30s lease
    running --> running : Heartbeat renews lease every 10s
    running --> queued : Process crash / lease expires (auto-recovered on startup)
    running --> completed : All modules & AI synthesis succeed
    running --> partially_completed : Skipped/failed module or offline Ollama fallback
    running --> failed : Unrecoverable orchestration error
    completed --> queued : User clicks Run (/rerun)
    partially_completed --> queued : User clicks Run (/rerun)
    failed --> queued : User clicks Run (/rerun)
```

### 2.5 Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    USERS ||--o{ INVESTIGATIONS : creates
    INVESTIGATIONS ||--|| INVESTIGATION_JOBS : schedules
    INVESTIGATIONS ||--o{ EVIDENCE : preserves
    INVESTIGATIONS ||--o{ MODULE_RESULTS : tracks
    INVESTIGATIONS ||--o{ METADATA_RECORDS : stores
    INVESTIGATIONS ||--o{ SOURCE_RECORDS : verifies
    INVESTIGATIONS ||--o{ INVESTIGATION_REPORTS : generates
    INVESTIGATIONS ||--o{ AUDIT_LOGS : logs

    USERS {
        int id PK
        string username UK
        string display_name
        string role
        boolean is_active
        datetime created_at
    }
    INVESTIGATIONS {
        string id PK
        string title
        text description
        text claims_text
        json submitted_urls
        string media_type
        string status
        string overall_assessment
        string confidence_level
        float confidence_score
        int suspicious_indicator_count
        text summary_text
        json synthesis_payload
        boolean ai_synthesis_available
        string ollama_model_used
        datetime created_at
    }
    INVESTIGATION_JOBS {
        int id PK
        string investigation_id FK
        string status
        int attempt_count
        string lease_owner
        datetime lease_expires_at
        text last_error
    }
    EVIDENCE {
        string id PK
        string investigation_id FK
        string original_filename
        string stored_filename UK
        string stored_path
        string analysis_copy_path
        string mime_type
        string media_type
        int file_size_bytes
        string sha256_hash
        string integrity_status
        datetime last_verified_at
    }
    MODULE_RESULTS {
        int id PK
        string investigation_id FK
        string module_name
        string display_name
        string status
        string confidence_level
        text summary
        json output_json
        json logs
        int attempts
        int duration_ms
    }
    METADATA_RECORDS {
        int id PK
        string investigation_id FK
        string evidence_id
        string file_format
        string dimensions
        float duration_seconds
        json codec_info
        json exif_data
        json raw_metadata
        json inconsistencies
    }
    SOURCE_RECORDS {
        int id PK
        string investigation_id FK
        string url
        string domain
        string fetch_status
        int http_status
        string page_title
        string published_date
        string stance
        text reliability_note
        text excerpt
        json matched_terms
    }
    INVESTIGATION_REPORTS {
        string id PK
        string investigation_id FK
        string file_path
        int file_size_bytes
        string sha256_hash
        datetime generated_at
    }
    AUDIT_LOGS {
        int id PK
        string investigation_id FK
        string evidence_id
        string event_type
        string actor
        json details
        datetime created_at
    }
```

---

## 3. What Every Part of the Project Does (Plain English + Technical Details)

### 3.1 Evidence Preservation & Digital Vault (`evidence_service.py`)
- **What it does:** When a file is uploaded, it streams the file in 64 KB chunks to enforce the `100 MB` limit, validates the extension and header bytes, computes the **SHA-256 hash**, moves the original file into `storage/evidence/` with **read-only permissions**, creates a separate editable copy in `storage/analysis/<id>/working_<name>`, and logs an `evidence_uploaded_and_preserved` event in the audit log.
- **Integrity Verification (`Verify SHA-256 Integrity` / `Verify Hash`):** Recomputes the SHA-256 of the file in `storage/evidence/`. If even **1 byte** changed, status becomes **`tampered`** (or **`missing`** if deleted); otherwise it stays **`verified`**.

### 3.2 Video Preprocessing (`media_service.py`)
- **Stream Probing:** Uses `FFprobe` if installed, or `PyAV` fallback, to extract container format, duration, bit rate, tags, video resolution/FPS/pixel format, and audio sample rate/channels.
- **Frame Sampling:** Uses OpenCV to pick up to **`8` evenly spaced frames** across the video timeline (`video_max_sampled_frames = 8`), saving full frames (`frame_XXXXXX.jpg`) and 320px thumbnails (`thumb_XXXXXX.jpg`).
- **Audio Extraction:** Uses `FFmpeg` (system or `imageio-ffmpeg`) or `PyAV` fallback to extract the video's audio track as `16-bit PCM WAV` at `22,050 Hz` mono (`extracted_audio.wav`). Skipped cleanly if the video is silent or exceeds `4.0` hours.

### 3.3 Module 1 — Image Forensics (`image_tools.py` & `image_forensics.py`)

Runs on standalone images and on each sampled video frame:

| Check | What It Does (Plain English) | Technical Metric / Threshold | Output Artifact / Indicator |
|---|---|---|---|
| **Perceptual Hashing** | Creates 4 visual fingerprints that stay similar even if the image is resized or re-saved. | `aHash`, `pHash`, `dHash`, `wHash` (`imagehash`) | Stored in `measurements.hashes`; `pHash` shared with Source Verification. |
| **Error Level Analysis (ELA)** | Re-saves the image at JPEG quality `90` and highlights pixel differences to spot regions compressed differently. | `ela_mean`, `ela_std`, `ela_p95`, `ela_max`, 4×4 grid `ela_tile_cv` | `*_ela.png`; flags **`ela_spatial_variance`** if `ela_tile_cv > 0.65` and `ela_mean > 1.5`. |
| **JPEG Quantization Analysis** | Reads actual JPEG quantization tables (`DQT`) to estimate prior compression quality. | `quantization_table_count`, `luma_qt_mean`, `estimated_jpeg_quality` (`10–100`) | Observations & scalar measurements. |
| **Multi-Quality JPEG Ghost** | Re-compresses across qualities `[60, 75, 85, 95]` to find which quality minimizes error and where spatial differences peak. | `jpeg_ghost_best_quality`, `jpeg_ghost_min_mean`, `jpeg_ghost_max_tile_cv` | Scalar measurements. |
| **Noise Residual Consistency** | Removes smooth detail via 3×3 median filter (`gray - median`) to inspect high-frequency sensor/compression grain across 4×4 tiles. | `noise_residual_std`, `noise_tile_cv`, `laplacian_sharpness` | Flags **`noise_inconsistency`** if `noise_tile_cv > 0.60` and `noise_std > 1.0`. |
| **JPEG 8×8 Blockiness** | Compares pixel gradient jumps along 8×8 JPEG grid edges vs. block interiors. | `jpeg_blockiness_ratio` | Flags **`block_boundary_discontinuity`** if ratio `> 1.45`. |
| **Copy-Move Screening (ORB + AKAZE + RANSAC)** | Searches for distant repeated patterns inside the same image (potential copy-paste/cloning) and verifies geometric alignment with RANSAC (`>= 8` inliers). Falls back from ORB to AKAZE for smoother regions. | `copy_move_detector` (`ORB` / `AKAZE`), `copy_move_candidate_matches`, `copy_move_geometric_inliers` | `*_suspicious_regions.png`; flags **`copy_move_similarity`** (`elevated` if `>= 20` inliers, else `moderate`). |
| **File Structure & EOF Trailing Bytes** | Parses JPEG markers (`SOI`, `APP0`, `APP1`, `DQT`, `SOF`, `SOS`, `EOI`/`FFD9`) and PNG chunks (`IHDR`–`IEND`) to detect hidden data appended after the end of the image. | `structure_markers`, `eof_marker`, `trailing_bytes_after_eof` | Flags **`eof_trailing_data`** if `trailing_bytes_after_eof > 0`. |
| **LSB Bit-Plane Screening** | Extracts the Least Significant Bit (`bit 0`) of every pixel to visualize hidden spatial noise/data. | `lsb_ones_ratio`, `lsb_adjacent_transition_rate` | `*_lsb.png`; flags **`lsb_high_entropy_pattern`** on lossless PNG/BMP/TIFF when ratio is `0.48–0.52` and transition rate `> 0.485`. |
| **Video Cross-Frame Temporal Check** | Compares ELA and noise across all sampled video frames to catch sudden frame-to-frame quality/noise shifts. | `ela_temporal_cv`, `noise_temporal_cv` | Flags **`inter_frame_noise_shift`** if `noise_temporal_cv > 0.45`. |

### 3.4 Module 2 — Audio Forensics (`audio_tools.py` & `audio_forensics.py`)

Processes audio in **bounded 30-second windows** (up to **4 hours** default) at up to `22,050 Hz` mono:

| Check | What It Does (Plain English) | Technical Metric / Threshold | Output Artifact / Indicator |
|---|---|---|---|
| **Waveform & Spectrogram** | Draws loudness over time and frequency energy (Hz) over time. | Downsampled `<= 8000` plot points; STFT (`n_fft=1024`, `hop=512`), `<= 6000` time bins | `*_waveform.png`, `*_spectrogram.png` |
| **Abrupt Energy Transitions** | Detects sudden loudness spikes that may indicate splicing, cuts, or loud transients. | `RMS delta > mean(deltas) + 4*std(deltas)` (min `0.05`); up to 15 timestamps | Flags **`abrupt_energy_transitions`** if `>= 3` points found. |
| **Background Noise-Floor Shift** | Compares the quietest background level (15th percentile RMS) between the first and second halves of the clip. | `noise_floor_ratio` | Flags **`noise_floor_shift`** if `noise_floor_ratio > 2.8` and duration `>= 1.0s`. |
| **Digital Clipping** | Checks what fraction of samples hit maximum distortion (`>= 0.99`). | `peak_amplitude`, `clipping_ratio` | Flags **`digital_clipping`** if `clipping_ratio > 0.02` (`> 2%`). |
| **Spectral & Segment Metrics** | Measures overall brightness, spread, noisiness, high/low frequency balance (`>=7kHz / <=4kHz`), and speech/silence segments (`top_db=35 dB`). | `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_rolloff_hz`, `spectral_flatness`, `high_low_band_ratio`, `non_silent_segments`, `silent_gaps` | Recorded in observations & JSON measurements. |
| **Local Speech Transcription** | Optional speech-to-text using local `faster-whisper` (`tiny` CPU int8). | Only runs if total recording duration `<= 60s` (`audio_transcription_max_seconds`) | Transcript text or explicit skip/unavailable reason. |

### 3.5 Module 3 — Metadata Analysis (`metadata_tools.py` & `metadata_analysis.py`)
- **Extracts:** EXIF/XMP/DPI/ICC tags (`ExifRead` + `Pillow` + optional `ExifTool`), media container streams (`PyAV`/`FFprobe`), and SHA-256 verification against intake hash.
- **Embedded Thumbnail Comparison:** Extracts `JPEGThumbnail` from EXIF (when present), computes its `pHash`, and compares it to the main image's `pHash`. Flags an inconsistency if `thumbnail_phash_distance >= 12` (indicates the main picture was edited/cropped without updating the EXIF thumbnail).
- **Provenance & Editing Software Checks:** Detects XMP edit history (`has_xmp_edit_history`), C2PA/JUMBF manifests (`has_c2pa_manifest`), and editing/encoding markers (`photoshop`, `gimp`, `premiere`, `after effects`, `davinci`, `final cut`, `audacity`, `capcut`, `lightroom`, `snapseed`, `canva`, `lavf`, `handbrake`).
- **Timestamp Checks:** Parses ISO and EXIF timestamps (preserving timezone offsets), flags future timestamps or `> 24h` gaps between `DateTimeOriginal` and other timestamps, and separates extraction errors from tampering suspicions.

### 3.6 Module 4 — Source Verification (`source_tools.py` & `source_verification.py`)
- **SSRF-Safe Retrieval:** Validates up to `10` user-supplied URLs and every redirect hop (max `5` redirects) via `is_safe_public_url()`, blocking loopback (`localhost`, `127.0.0.1`, `::1`), private (`10.x`, `192.168.x`, `172.16–31.x`), link-local, and reserved IPs.
- **Text & Cue Comparison:** Strips scripts/styles via `BeautifulSoup`, extracts page title, published date, and 600-char excerpt, extracts up to `20` keywords (`>= 4` chars) from `claims_text`, and checks sentence-level **supporting cues** (`confirmed`, `official`, `authentic`, `verified`, `statement`, `announced`, `press release`) vs. **contradiction cues** (`false`, `fake`, `fabricated`, `debunked`, `altered`, `manipulated`, `doctored`, `misleading`, `hoax`, `satire`, `deepfake`, `unverified`).
- **Cross-Media Image Match:** If a visual `pHash` is available, checks up to 3 `<img>` elements on fetched pages (`< 5 MB`) and records matches with `phash_distance <= 10`.

### 3.7 Module 5 — Evidence Synthesizer & Alignment (`evidence_synthesizer.py` & `ollama_service.py`)
- **Model Selection:** Connects to local Ollama (`/api/tags`), uses the configured model (`qwen3.5:2b` in `.env` or `llama3.1:8b` default) if installed, otherwise auto-selects from `["qwen2.5:7b", "llama3.1:8b", "gemma3:4b"]` or any installed model.
- **Bounded Context:** Sends ONLY structured text summaries and scalar metrics (`original_media_sent_to_model: false`), marks skipped modules (`applicable: false`), and calls `/api/chat` with `format="json"`, `think=False`, `num_ctx=4096`, `num_predict=1600`.
- **Deterministic Post-Validation Alignment:** Prevents small local models from contradicting indicator counts:
  - `>= 4` indicators or any `elevated` severity / integrity mismatch $\rightarrow$ enforces at least **`elevated_indicators_require_review`**.
  - `1–3` non-elevated indicators $\rightarrow$ enforces at least **`moderate_indicators_require_review`**.
  - `0` indicators $\rightarrow$ clamps over-escalated `*_indicators_require_review` back to **`low_concern`**.
  - Clamps `confidence_score` to `[0.05, 0.85]`.
- **Non-LLM Fallback:** If Ollama is offline or times out, generates an honest deterministic synthesis using the exact same indicator-tier rules.

### 3.8 PDF Forensic Report (`pdf_report.py`)
- Builds an A4 multi-page PDF (`storage/reports/TruthTrace_Report_<id>_<timestamp>.pdf`) containing cover metadata, case description/claims, mandatory disclaimer, evidence SHA-256 details, synthesizer breakdown, module-by-module findings, embedded visualization images (ELA, LSB, Copy-Move Overlay, Waveform, Spectrogram), source verification table, and chronological chain-of-custody table.

---

## 4. Web UI Pages, Buttons & APIs

### 4.1 Frontend Pages (`pages.py` & `frontend/templates/`)
| Route | Page | What It Shows & Key Controls |
|---|---|---|
| `GET /` | **Dashboard** (`dashboard.html`) | 5 KPIs, Media Distribution doughnut chart, Module Activity list, Recent Investigation History, Ollama status warning banner. |
| `GET /new` | **New Investigation** (`new_investigation.html`) | Drag-and-drop file upload (100 MB max), Title, Description, Claims, Source URLs, **Start Investigation** button. |
| `GET /investigations/{id}` | **Investigation Workspace** (`investigation_detail.html`) | Live WebSocket/polling pipeline cards, **Verify SHA-256 Integrity**, **`Run`** (re-runs modules), **Download PDF Report**, Media & Visualization viewer (Preview, ELA, LSB, Copy-Move, Video Frames, Waveform, Spectrogram), Assessment & Chart.js indicator bar chart, and 6 detail tabs (Synthesis, Image, Audio, Metadata, Source Verification, Chain of Custody). |
| `GET /vault` | **Evidence Vault** (`vault.html`) | Table of all preserved files, SHA-256 hashes, integrity badges, **Verify Hash**, **Custody** modal, **Open Case**, and **Refresh Vault**. |
| `GET /history` | **Investigation History** (`history.html`) | Keyword search + Media Type + Status filters, **Open** and **PDF** download links. |
| `GET /settings` | **Settings & Ollama** (`settings.html`) | Ollama Base URL & Model selector (**Save Ollama Configuration**), installed/recommended models, FFmpeg/FFprobe/ExifTool availability, storage usage, and **Backup SQLite DB**. |

### 4.2 REST & WebSocket Endpoints
- **Investigations (`/api/investigations`):** `POST ""` (upload & queue), `GET ""` (search/filter), `GET "/{id}"` (full DTO), `GET "/{id}/progress"` (polling), `GET "/{id}/media"`, `GET "/{id}/artifacts/{subpath}"`, `POST "/{id}/report"`, `GET "/{id}/report/download"`, `POST "/{id}/rerun"`.
- **WebSocket:** `WS /ws/investigations/{id}` (streams live module status snapshots every 1s until terminal state).
- **Evidence Vault (`/api/vault`):** `GET ""`, `POST "/{evidence_id}/verify"`, `GET "/{evidence_id}/custody"`.
- **System (`/api/system`):** `GET "/dashboard"`, `GET "/health"`, `POST "/ollama/config"`, `POST "/backup"`.

---

## 5. Security Controls & Supported Formats (`security.py` & `config.py`)

- **Allowed Formats (validated by extension AND file header magic bytes):**
  - **Image:** `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`
  - **Video:** `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`
  - **Audio:** `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`
- **Blocked Uploads:** `.exe`, `.dll`, `.bat`, `.cmd`, `.ps1`, `.sh`, `.vbs`, `.js`, `.msi`, `.scr`, `.com`, `.pif`, `.html`, `.htm`, `.svg`, `.php`, `.py`, `.rb`, 0-byte files, magic-byte mismatches (`MZ`, `<html`, `<!doctype`, `<script`, `<?php`, `#!`), and files `> MAX_UPLOAD_SIZE_MB` (HTTP `413`).
- **Path Traversal Defense:** `sanitize_filename()` + `ensure_within_directory()` on all storage and artifact paths.
- **SSRF Defense:** `is_safe_public_url()` blocks private/loopback/link-local hosts and revalidates every redirect target.
- **HTTP Security Headers & CORS:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: same-origin`, local origin CORS (`GET`, `POST`, `DELETE`), and optional `X-API-Token` (`API_ACCESS_TOKEN`).

---

## 6. Configuration Defaults (`backend/config.py`)

| Setting | Default | Purpose |
|---|---|---|
| `APP_HOST` / `APP_PORT` | `127.0.0.1` / `8000` | Local Uvicorn server address |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1:8b` | Local Ollama endpoint & preferred model (`.env` currently uses `qwen3.5:2b`) |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | LLM request timeout |
| `MAX_UPLOAD_SIZE_MB` | `100` | Maximum uploaded evidence size |
| `VIDEO_MAX_SAMPLED_FRAMES` | `8` | Frames sampled per video |
| `MAX_AUDIO_ANALYSIS_HOURS` | `4.0` | Maximum audio/video-audio duration analyzed |
| `AUDIO_TRANSCRIPTION_MAX_SECONDS` | `60` | Maximum clip length for Whisper transcription |
| `SOURCE_FETCH_TIMEOUT_SECONDS` | `12` | Timeout per public URL fetch |

---

## 7. Complete Project File Map

```text
Truthtrace_AI/
├── run.py                                  # Starts Uvicorn server (backend.main:app)
├── requirements.txt                        # FastAPI, OpenCV, Pillow, Librosa, PyAV, ReportLab, Pytest, etc.
├── .env / .env.example                     # Runtime environment configuration
├── README.md                               # Quick-start setup & overview
├── PROJECT_SUMMARY.md                      # This complete reference & diagram guide
├── backend/
│   ├── main.py                             # FastAPI setup, security headers, CORS, WebSocket endpoint
│   ├── config.py                           # Pydantic Settings & storage directory paths
│   ├── database.py                         # SQLAlchemy engine (WAL mode), init_db, online SQLite backup
│   ├── models/db_models.py                 # 9 SQLAlchemy ORM tables
│   ├── schemas/api_schemas.py              # Pydantic request/response & synthesizer schemas
│   ├── agents/                             # 5 forensic modules (base, image, audio, metadata, source, synthesizer)
│   ├── forensic_tools/                     # Core analysis algorithms (image_tools, audio_tools, metadata_tools, source_tools)
│   ├── orchestrator/investigation_orchestrator.py  # 3-stage concurrent coordinator, timeouts, retries, finalization
│   ├── services/                           # evidence_service, investigation_queue, media_service, ollama_service
│   ├── routes/                             # pages.py, investigations.py, vault.py, system.py
│   ├── report_generator/pdf_report.py      # ReportLab PDF builder
│   └── utils/                              # security.py, logging_utils.py
├── frontend/
│   ├── templates/                          # base.html, dashboard.html, new_investigation.html, investigation_detail.html, vault.html, history.html, settings.html
│   └── static/                             # css/style.css, js/app.js, js/dashboard.js, js/new_investigation.js, js/investigation_detail.js
├── storage/                                # Runtime data: truthtrace.db, evidence/, analysis/, reports/, temporary/, backups/
└── tests/                                  # 39 automated pytest tests across 5 test modules
```

---

## 8. Setup, Execution & Automated Testing

1. **Run the Server:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ollama serve
   python run.py
   ```
   Open `http://127.0.0.1:8000` in your browser.
2. **Run the Full Automated Test Suite (`39` tests):**
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

---

## 9. Limitations & Ethical Scope

- **Triage Signals Only:** Image (ELA, JPEG Ghost, noise, ORB/AKAZE, LSB) and audio (abrupt transitions, noise-floor shifts, clipping) checks do **not** replace trained forensic classifiers or human expert verification.
- **Video Frame Sampling:** Visual checks inspect `8` sampled frames by default, so brief single-frame edits between sampled timestamps can be missed.
- **LLM Scope:** Ollama receives structured text findings only, never raw pixels or audio waves.
- **Single-Process Queue:** The built-in SQLite worker is designed for a single local Uvicorn process.
