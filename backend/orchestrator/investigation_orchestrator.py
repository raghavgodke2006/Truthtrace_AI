"""Central multi-agent orchestrator managing independent forensic agents, retries, timeouts, and DB persistence."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional

from backend.agents.audio_forensics import AudioForensicsAgent
from backend.agents.base import AgentContext, BaseForensicAgent
from backend.agents.evidence_synthesizer import EvidenceSynthesizerAgent
from backend.agents.image_forensics import ImageForensicsAgent
from backend.agents.metadata_analysis import MetadataAnalysisAgent
from backend.agents.source_verification import SourceVerificationAgent
from backend.config import get_settings
from backend.database import session_scope
from backend.models.db_models import (
    AgentResult,
    Evidence,
    Investigation,
    MetadataRecord,
    SourceRecord,
)
from backend.report_generator.pdf_report import generate_investigation_pdf
from backend.schemas.api_schemas import AgentOutputSchema
from backend.services.evidence_service import log_audit_event
from backend.services.media_service import (
    extract_audio_from_video,
    probe_media_streams,
    sample_video_frames,
)
from backend.utils.logging_utils import get_logger


logger = get_logger(__name__)

AGENT_DEFINITIONS = [
    ("image_forensics", "Image Forensics Agent"),
    ("audio_forensics", "Audio Forensics Agent"),
    ("metadata_analysis", "Metadata Analysis Agent"),
    ("source_verification", "Source Verification Agent"),
    ("evidence_synthesizer", "Evidence Synthesizer Agent"),
]


class InvestigationOrchestrator:
    """Coordinates media pre-processing, parallel agent execution, synthesis, and report generation."""

    def __init__(
        self,
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.cfg = get_settings()
        self.progress_callback = progress_callback

    def initialize_agent_rows(self, investigation_id: str) -> None:
        """Create initial 'pending' AgentResult rows for UI progress tracking."""
        with session_scope() as db:
            existing = {
                row.agent_name
                for row in db.query(AgentResult).filter_by(investigation_id=investigation_id).all()
            }
            for agent_name, display_name in AGENT_DEFINITIONS:
                if agent_name not in existing:
                    db.add(
                        AgentResult(
                            investigation_id=investigation_id,
                            agent_name=agent_name,
                            display_name=display_name,
                            status="pending",
                            logs=["Queued for execution."],
                        )
                    )

    def run_investigation(self, investigation_id: str) -> None:
        """Execute full investigation workflow cleanly; resilient to individual agent failures."""
        with session_scope() as db:
            inv = db.query(Investigation).filter_by(id=investigation_id).first()
            ev = db.query(Evidence).filter_by(investigation_id=investigation_id).first()
            if not inv or not ev:
                logger.error("Cannot run investigation %s: missing investigation or evidence record.", investigation_id)
                return

            inv.status = "running"
            log_audit_event(
                db,
                event_type="investigation_started",
                investigation_id=investigation_id,
                evidence_id=ev.id,
                details={"media_type": inv.media_type},
            )
            ctx = AgentContext(
                investigation_id=inv.id,
                evidence_id=ev.id,
                media_type=inv.media_type,
                working_file_path=Path(ev.analysis_copy_path or ev.stored_path),
                analysis_dir=self.cfg.analysis_dir / inv.id,
                sha256_hash=ev.sha256_hash,
                title=inv.title,
                description=inv.description,
                claims_text=inv.claims_text,
                submitted_urls=list(inv.submitted_urls or []),
            )

        self._emit_progress(investigation_id, {"event": "investigation_running"})

        # Video preprocessing: extract frames + audio + probe metadata before launching parallel agents
        if ctx.media_type == "video":
            self._prepare_video_artifacts(ctx)

        # Stage 1: Run Image, Audio, and Metadata agents independently in parallel
        primary_agents: List[BaseForensicAgent] = [
            ImageForensicsAgent(),
            AudioForensicsAgent(),
            MetadataAnalysisAgent(),
        ]
        prior_outputs: Dict[str, Dict[str, Any]] = {}

        with ThreadPoolExecutor(max_workers=3) as pool:
            future_map = {
                pool.submit(self._execute_agent_with_retry, agent, ctx): agent
                for agent in primary_agents
            }
            for future, agent in future_map.items():
                out = future.result()
                prior_outputs[agent.agent_name] = out.model_dump()

        # Stage 2: Source Verification (can use perceptual hash from Image Forensics)
        ctx.prior_agent_outputs = prior_outputs
        source_agent = SourceVerificationAgent()
        source_out = self._execute_agent_with_retry(source_agent, ctx)
        prior_outputs[source_agent.agent_name] = source_out.model_dump()
        ctx.prior_agent_outputs = prior_outputs

        # Stage 3: Evidence Synthesizer (uses Ollama local LLM or honest deterministic fallback)
        synth_agent = EvidenceSynthesizerAgent()
        synth_out = self._execute_agent_with_retry(synth_agent, ctx)

        # Persist MetadataRecord, SourceRecords, overall Investigation assessment, and generate PDF
        self._finalize_investigation(ctx, prior_outputs, synth_out)
        self._emit_progress(investigation_id, {"event": "investigation_finished"})

    def _prepare_video_artifacts(self, ctx: AgentContext) -> None:
        """Extract sampled frames, thumbnails, and audio track from uploaded video."""
        try:
            ctx.video_probe_info = probe_media_streams(ctx.working_file_path)
            frames_dir = ctx.analysis_dir / "frames"
            frame_res = sample_video_frames(
                ctx.working_file_path,
                frames_dir,
                max_frames=self.cfg.video_max_sampled_frames,
            )
            if frame_res.get("valid"):
                ctx.sampled_frames = frame_res.get("frames", [])

            format_info = ctx.video_probe_info.get("format") or {}
            try:
                video_duration = float(format_info.get("duration") or 0)
            except (TypeError, ValueError):
                video_duration = 0
            if video_duration > self.cfg.max_audio_analysis_hours * 3600:
                ctx.video_audio_error = (
                    f"Audio analysis was skipped because video duration exceeds the configured "
                    f"{self.cfg.max_audio_analysis_hours:.2f}-hour limit."
                )
                return

            extracted_wav = ctx.analysis_dir / "extracted_audio.wav"
            audio_res = extract_audio_from_video(ctx.working_file_path, extracted_wav)
            if audio_res.get("extracted"):
                ctx.extracted_audio_path = extracted_wav
            else:
                ctx.video_audio_error = audio_res.get("reason") or "Video audio extraction failed."
        except Exception as exc:
            logger.exception("Video preprocessing error for %s: %s", ctx.investigation_id, exc)
            ctx.video_audio_error = f"Video audio preprocessing failed: {exc}"

    def _execute_agent_with_retry(self, agent: BaseForensicAgent, ctx: AgentContext) -> AgentOutputSchema:
        """Run a single agent with timeout, retries, status updates, and error isolation."""
        self._update_agent_db(
            ctx.investigation_id,
            agent.agent_name,
            status="running",
            started_at=datetime.now(timezone.utc),
            logs=[f"Started {agent.display_name}."],
        )
        self._emit_progress(ctx.investigation_id, {"event": "agent_running", "agent": agent.agent_name})

        max_attempts = max(1, self.cfg.agent_max_retries + 1)
        last_error: Optional[str] = None
        start_perf = time.perf_counter()
        agent_timeout = (
            max(self.cfg.agent_timeout_seconds, self.cfg.ollama_timeout_seconds + 15)
            if agent.agent_name == "evidence_synthesizer"
            else max(self.cfg.agent_timeout_seconds, self.cfg.audio_agent_timeout_seconds)
            if agent.agent_name == "audio_forensics"
            else self.cfg.agent_timeout_seconds
        )

        for attempt in range(1, max_attempts + 1):
            single_pool = ThreadPoolExecutor(max_workers=1)
            try:
                fut = single_pool.submit(agent.run, ctx)
                output = fut.result(timeout=agent_timeout)

                duration_ms = int((time.perf_counter() - start_perf) * 1000)
                self._update_agent_db(
                    ctx.investigation_id,
                    agent.agent_name,
                    status=output.status,
                    confidence_level=output.confidence_level,
                    summary=output.summary,
                    output_json=output.model_dump(),
                    logs=output.logs,
                    error_message=output.error,
                    attempts=attempt,
                    completed_at=datetime.now(timezone.utc),
                    duration_ms=duration_ms,
                )
                self._emit_progress(
                    ctx.investigation_id,
                    {"event": "agent_done", "agent": agent.agent_name, "status": output.status},
                )
                return output
            except FutureTimeoutError:
                last_error = f"{agent.display_name} timed out after {agent_timeout}s (attempt {attempt}/{max_attempts})."
                logger.warning(last_error)
                if agent.agent_name == "audio_forensics":
                    break
            except Exception as exc:
                last_error = f"{agent.display_name} failed on attempt {attempt}/{max_attempts}: {exc}"
                logger.exception(last_error)
            finally:
                single_pool.shutdown(wait=False, cancel_futures=True)

        duration_ms = int((time.perf_counter() - start_perf) * 1000)
        failed_output = AgentOutputSchema(
            agent_name=agent.agent_name,
            display_name=agent.display_name,
            status="failed",
            confidence_level="unavailable",
            summary=f"{agent.display_name} failed; other agents continued independently.",
            error=last_error,
            logs=[last_error or "Unknown failure."],
        )
        self._update_agent_db(
            ctx.investigation_id,
            agent.agent_name,
            status="failed",
            confidence_level="unavailable",
            summary=failed_output.summary,
            output_json=failed_output.model_dump(),
            logs=failed_output.logs,
            error_message=last_error,
            attempts=max_attempts,
            completed_at=datetime.now(timezone.utc),
            duration_ms=duration_ms,
        )
        self._emit_progress(
            ctx.investigation_id,
            {"event": "agent_failed", "agent": agent.agent_name, "error": last_error},
        )
        return failed_output

    @staticmethod
    def _update_agent_db(
        investigation_id: str,
        agent_name: str,
        **fields: Any,
    ) -> None:
        with session_scope() as db:
            row = (
                db.query(AgentResult)
                .filter_by(investigation_id=investigation_id, agent_name=agent_name)
                .first()
            )
            if not row:
                return
            for key, value in fields.items():
                setattr(row, key, value)

    def _finalize_investigation(
        self,
        ctx: AgentContext,
        prior_outputs: Dict[str, Dict[str, Any]],
        synth_out: AgentOutputSchema,
    ) -> None:
        with session_scope() as db:
            inv = db.query(Investigation).filter_by(id=ctx.investigation_id).first()
            if not inv:
                return

            # Store structured MetadataRecord
            meta_meas = (prior_outputs.get("metadata_analysis") or {}).get("measurements") or {}
            if meta_meas:
                db.query(MetadataRecord).filter_by(investigation_id=ctx.investigation_id).delete()
                db.add(
                    MetadataRecord(
                        investigation_id=ctx.investigation_id,
                        evidence_id=ctx.evidence_id,
                        file_format=meta_meas.get("file_format"),
                        dimensions=meta_meas.get("dimensions"),
                        duration_seconds=meta_meas.get("duration_seconds"),
                        codec_info=meta_meas.get("codec_info"),
                        exif_data=meta_meas.get("exif_data"),
                        raw_metadata=meta_meas.get("raw_metadata"),
                        inconsistencies=meta_meas.get("inconsistencies") or [],
                    )
                )

            # Store structured SourceRecords
            src_meas = (prior_outputs.get("source_verification") or {}).get("measurements") or {}
            db.query(SourceRecord).filter_by(investigation_id=ctx.investigation_id).delete()
            for rec in src_meas.get("source_records") or []:
                db.add(
                    SourceRecord(
                        investigation_id=ctx.investigation_id,
                        url=rec.get("url", ""),
                        domain=rec.get("domain"),
                        fetch_status=rec.get("fetch_status", "unavailable"),
                        http_status=rec.get("http_status"),
                        page_title=rec.get("page_title"),
                        published_date=rec.get("published_date"),
                        stance=rec.get("stance", "unavailable"),
                        reliability_note=rec.get("reliability_note"),
                        excerpt=rec.get("excerpt"),
                        matched_terms=rec.get("matched_terms") or [],
                    )
                )

            # Count indicators across primary agents
            total_indicators = sum(
                len((out or {}).get("indicators") or [])
                for out in prior_outputs.values()
            )
            failed_agents = [
                name for name, out in prior_outputs.items() if (out or {}).get("status") == "failed"
            ]

            synth_meas = synth_out.measurements or {}
            inv.overall_assessment = synth_meas.get("overall_assessment", "inconclusive")
            inv.confidence_level = synth_meas.get("confidence_level", "low")
            inv.confidence_score = synth_meas.get("confidence_score")
            inv.suspicious_indicator_count = total_indicators
            inv.summary_text = synth_out.summary
            inv.synthesis_payload = synth_meas
            inv.ai_synthesis_available = bool(synth_meas.get("ai_synthesis_available", False))
            inv.ollama_model_used = synth_meas.get("ollama_model_used")
            inv.completed_at = datetime.now(timezone.utc)

            if failed_agents or synth_out.status in {"failed", "partially_completed"}:
                inv.status = "partially_completed"
            else:
                inv.status = "completed"

            log_audit_event(
                db,
                event_type="investigation_completed",
                investigation_id=ctx.investigation_id,
                evidence_id=ctx.evidence_id,
                details={
                    "status": inv.status,
                    "overall_assessment": inv.overall_assessment,
                    "indicator_count": total_indicators,
                    "ai_synthesis_available": inv.ai_synthesis_available,
                    "failed_agents": failed_agents,
                },
            )
            db.flush()

            # Generate PDF report automatically
            try:
                rep = generate_investigation_pdf(db, ctx.investigation_id)
                log_audit_event(
                    db,
                    event_type="pdf_report_generated",
                    investigation_id=ctx.investigation_id,
                    evidence_id=ctx.evidence_id,
                    details={"report_id": rep.id, "sha256": rep.sha256_hash},
                )
            except Exception as exc:
                logger.exception("PDF generation failed for %s: %s", ctx.investigation_id, exc)

    def _emit_progress(self, investigation_id: str, payload: Dict[str, Any]) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(investigation_id, payload)
            except Exception:
                pass
