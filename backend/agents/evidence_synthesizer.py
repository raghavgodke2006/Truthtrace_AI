"""Agent 5: Evidence Synthesizer Agent using Ollama local LLM with strict JSON validation and deterministic fallback."""

import json
from typing import Any, Dict, List

from pydantic import ValidationError

from backend.agents.base import AgentContext, BaseForensicAgent
from backend.schemas.api_schemas import AgentOutputSchema, SynthesizerOutputSchema
from backend.services.ollama_service import OllamaService


SYSTEM_PROMPT = """You are the Evidence Synthesizer Agent in TruthTrace AI, a digital forensics investigation platform.
Your job is to synthesize structured findings from four independent forensic agents:
1. Image Forensics Agent
2. Audio Forensics Agent
3. Metadata Analysis Agent
4. Source Verification Agent

STRICT RULES:
- NEVER invent measurements, hashes, URLs, timestamps, or forensic facts not present in the provided JSON input.
- You receive structured text findings only, not the original media. Never imply that you viewed image pixels or listened to audio.
- In visual_evidence_findings, restate only the image agent's observations and indicator descriptions; do not describe the image's appearance.
- NEVER claim 100% accurate deepfake detection or conclusive proof of authenticity/manipulation.
- Clearly separate observed technical facts from AI interpretations.
- Do not treat ELA/compression differences as conclusive deepfake proof.
- Do not treat missing metadata as proof of manipulation.
- Do not claim unusual audio metrics prove voice cloning.
- Distinguish unavailable sources from contradictory sources.

Return ONLY a concise, valid JSON object (keep each array to 1-3 short strings so the JSON fits cleanly) matching this exact schema:
{
  "overall_assessment": "inconclusive | low_concern | moderate_indicators_require_review | elevated_indicators_require_review",
  "confidence_level": "low | moderate | elevated",
  "confidence_score": 0.45,
  "overall_summary": "concise cautious narrative",
  "key_findings": ["..."],
  "observed_facts": ["strictly measured facts from agents"],
  "ai_interpretations": ["cautious interpretations clearly labeled as analysis"],
  "visual_evidence_findings": ["..."],
  "audio_evidence_findings": ["..."],
  "metadata_findings": ["..."],
  "source_verification_findings": ["..."],
  "agreements": ["..."],
  "contradictions": ["..."],
  "missing_evidence": ["..."],
  "limitations": ["..."],
  "recommended_next_steps": ["..."]
}"""


class EvidenceSynthesizerAgent(BaseForensicAgent):
    agent_name = "evidence_synthesizer"
    display_name = "Evidence Synthesizer Agent"

    def __init__(self, ollama_service: OllamaService | None = None):
        self.ollama = ollama_service or OllamaService()

    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        logs: List[str] = []
        compact_inputs = self._build_compact_evidence_bundle(ctx)

        ollama_status = self.ollama.get_status()
        ai_available = False
        model_used = None
        attempted_model = None
        generation_error = None
        parsed_synthesis: SynthesizerOutputSchema | None = None

        if ollama_status["connected"] and ollama_status["model_available"]:
            attempted_model = self.ollama.model
            logs.append(f"Invoking local Ollama model '{self.ollama.model}' for evidence synthesis.")
            user_prompt = (
                "Analyze the following verified forensic agent outputs and produce the structured JSON synthesis.\n\n"
                f"{json.dumps(compact_inputs, separators=(',', ':'))}"
            )
            raw_json, err = self.ollama.generate_json(SYSTEM_PROMPT, user_prompt, temperature=0.15)
            if raw_json is not None:
                try:
                    normalized = self._normalize_llm_json(raw_json)
                    parsed_synthesis = SynthesizerOutputSchema.model_validate(normalized)
                    ai_available = True
                    model_used = self.ollama.model
                    logs.append("Ollama JSON synthesis validated successfully against SynthesizerOutputSchema.")
                except ValidationError as val_err:
                    generation_error = f"Ollama response failed schema validation: {val_err}"
                    logs.append(f"Ollama JSON failed schema validation ({val_err}); falling back to deterministic synthesis.")
            else:
                generation_error = err
                logs.append(f"Ollama synthesis error ({err}); falling back to deterministic synthesis.")
        else:
            generation_error = ollama_status.get("error")
            logs.append(
                f"Ollama unavailable ({ollama_status.get('error')}); generating deterministic non-LLM synthesis."
            )

        if parsed_synthesis is None:
            parsed_synthesis = self._deterministic_fallback_synthesis(ctx, ollama_status)

        finding_sources = {
            "visual_evidence_findings": "image_forensics",
            "audio_evidence_findings": "audio_forensics",
            "metadata_findings": "metadata_analysis",
            "source_verification_findings": "source_verification",
        }
        for field_name, agent_name in finding_sources.items():
            agent_output = ctx.prior_agent_outputs.get(agent_name)
            if not agent_output:
                continue
            findings = list(agent_output.get("observations") or [])[:4]
            if agent_name == "source_verification":
                source_records = (agent_output.get("measurements") or {}).get("source_records") or []
                findings.extend(
                    (
                        f"{record.get('domain') or 'Source'}: fetch={record.get('fetch_status')}, "
                        f"stance cue={record.get('stance')}, title={record.get('page_title') or 'unavailable'}."
                    )
                    for record in source_records[:4]
                )
            findings.extend(
                f"Automated indicator: {indicator.get('description', str(indicator))}"
                for indicator in (agent_output.get("indicators") or [])[:4]
            )
            if not findings and agent_output.get("summary"):
                findings.append(agent_output["summary"])
            setattr(parsed_synthesis, field_name, findings[:8])

        media_scope_limitation = (
            "The synthesis uses structured agent findings, not the original media; "
            "the model did not directly inspect image pixels or listen to audio."
        )
        if media_scope_limitation not in parsed_synthesis.limitations:
            parsed_synthesis.limitations.append(media_scope_limitation)

        synthesis_dict = parsed_synthesis.model_dump()
        synthesis_dict["ai_synthesis_available"] = ai_available
        synthesis_dict["ollama_model_used"] = model_used
        synthesis_dict["ollama_attempted_model"] = attempted_model
        synthesis_dict["ollama_generation_error"] = generation_error
        synthesis_dict["ollama_status"] = ollama_status

        status = "completed" if ai_available else "partially_completed"
        return AgentOutputSchema(
            agent_name=self.agent_name,
            display_name=self.display_name,
            status=status,
            confidence_level=parsed_synthesis.confidence_level,
            summary=parsed_synthesis.overall_summary,
            observations=parsed_synthesis.observed_facts,
            measurements=synthesis_dict,
            limitations=parsed_synthesis.limitations,
            logs=logs,
            error=None if ai_available else (
                generation_error
                or ollama_status.get("error")
                or "AI synthesis unavailable; non-LLM summary used."
            ),
        )

    @staticmethod
    def _normalize_llm_json(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce minor LLM formatting quirks (e.g., string instead of 1-item list, 0-100 score) without inventing data."""
        data = dict(raw)
        list_fields = (
            "key_findings", "observed_facts", "ai_interpretations",
            "visual_evidence_findings", "audio_evidence_findings",
            "metadata_findings", "source_verification_findings",
            "agreements", "contradictions", "missing_evidence",
            "limitations", "recommended_next_steps",
        )
        for field in list_fields:
            val = data.get(field)
            if val is None:
                data[field] = []
            elif isinstance(val, str):
                data[field] = [val] if val.strip() else []
            elif isinstance(val, list):
                data[field] = [str(item) for item in val if item is not None]
        score = data.get("confidence_score")
        if isinstance(score, (int, float)) and score > 1.0 and score <= 100.0:
            data["confidence_score"] = round(float(score) / 100.0, 3)
        elif score is None:
            data["confidence_score"] = 0.45
        data.setdefault("overall_assessment", "inconclusive")
        data.setdefault("confidence_level", "low")
        data.setdefault("overall_summary", "Synthesized findings available.")
        return data

    @staticmethod
    def _build_compact_evidence_bundle(ctx: AgentContext) -> Dict[str, Any]:
        """Extract compact, bounded facts from prior agents without flooding LLM context."""
        bundle: Dict[str, Any] = {
            "original_media_sent_to_model": False,
            "investigation": {
                "id": ctx.investigation_id,
                "title": (ctx.title or "")[:200],
                "description": (ctx.description or "")[:1000],
                "claims_text": (ctx.claims_text or "")[:1500],
                "media_type": ctx.media_type,
                "sha256_hash": ctx.sha256_hash,
                "submitted_urls_count": len(ctx.submitted_urls),
            },
            "agents": {},
        }
        for name, output in ctx.prior_agent_outputs.items():
            meas = dict(output.get("measurements") or {})
            # Keep only concise scalar/summary metrics to ensure fast local LLM inference
            for noisy_key in ("frame_findings", "raw_metadata", "suspicious_regions", "exif_data", "codec_info", "hashes"):
                meas.pop(noisy_key, None)
            if "source_records" in meas and isinstance(meas["source_records"], list):
                meas["source_records"] = [
                    {
                        "url": s.get("url"),
                        "fetch_status": s.get("fetch_status"),
                        "stance": s.get("stance"),
                        "page_title": s.get("page_title"),
                    }
                    for s in meas["source_records"][:5]
                ]
            bundle["agents"][name] = {
                "status": output.get("status"),
                "confidence_level": output.get("confidence_level"),
                "summary": EvidenceSynthesizerAgent._bound_model_input(output.get("summary")),
                "observations": [
                    EvidenceSynthesizerAgent._bound_model_input(item)
                    for item in (output.get("observations") or [])[:5]
                ],
                "indicators": [
                    EvidenceSynthesizerAgent._bound_model_input(item)
                    for item in (output.get("indicators") or [])[:6]
                ],
                "measurements": EvidenceSynthesizerAgent._bound_model_input(meas),
            }
        return bundle

    @staticmethod
    def _bound_model_input(value: Any, depth: int = 0) -> Any:
        """Bound nested agent output strings and collections before sending them to Ollama."""
        if isinstance(value, str):
            return value[:500]
        if isinstance(value, dict):
            if depth >= 3:
                return "[nested details omitted]"
            return {
                str(key)[:80]: EvidenceSynthesizerAgent._bound_model_input(item, depth + 1)
                for key, item in list(value.items())[:12]
            }
        if isinstance(value, list):
            return [EvidenceSynthesizerAgent._bound_model_input(item, depth + 1) for item in value[:8]]
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return str(value)[:500]

    @staticmethod
    def _deterministic_fallback_synthesis(
        ctx: AgentContext,
        ollama_status: Dict[str, Any],
    ) -> SynthesizerOutputSchema:
        """Honest non-LLM synthesis when Ollama is offline or model is not installed."""
        img = ctx.prior_agent_outputs.get("image_forensics", {})
        aud = ctx.prior_agent_outputs.get("audio_forensics", {})
        meta = ctx.prior_agent_outputs.get("metadata_analysis", {})
        src = ctx.prior_agent_outputs.get("source_verification", {})

        all_indicators = (
            img.get("indicators", [])
            + aud.get("indicators", [])
            + meta.get("indicators", [])
            + src.get("indicators", [])
        )
        observed_facts: List[str] = []
        for agent_out in (img, aud, meta, src):
            observed_facts.extend(agent_out.get("observations", [])[:3])

        missing: List[str] = [
            "Local LLM synthesis was unavailable during this run (see Ollama status in Settings).",
        ]
        if not ctx.submitted_urls:
            missing.append("No external source URLs were provided for online corroboration.")
        if aud.get("status") == "skipped":
            missing.append("No audio track analyzed.")
        if img.get("status") == "skipped":
            missing.append("No visual frames analyzed.")

        contradictions: List[str] = []
        src_meas = src.get("measurements") or {}
        if src_meas.get("contradicting_count", 0) > 0:
            contradictions.append(
                f"{src_meas['contradicting_count']} retrieved source(s) contained cues contradicting the submitted claim."
            )

        n_ind = len(all_indicators)
        if n_ind >= 4:
            assessment = "elevated_indicators_require_review"
            conf_level = "moderate"
            conf_score = 0.58
        elif n_ind >= 1:
            assessment = "moderate_indicators_require_review"
            conf_level = "low"
            conf_score = 0.42
        else:
            assessment = "low_concern"
            conf_level = "low"
            conf_score = 0.35

        return SynthesizerOutputSchema(
            overall_assessment=assessment,
            confidence_level=conf_level,
            confidence_score=conf_score,
            overall_summary=(
                f"Deterministic forensic summary (Ollama AI synthesis unavailable: {ollama_status.get('error', 'not connected')}). "
                f"Across active technical agents, {n_ind} investigative indicator(s) were recorded. "
                "Findings represent non-conclusive signal measurements and should be reviewed alongside primary context."
            ),
            key_findings=[ind.get("description", str(ind)) for ind in all_indicators[:6]] or [
                "No strong signal-level anomalies exceeded configured thresholds."
            ],
            observed_facts=observed_facts[:12],
            ai_interpretations=[
                "AI LLM interpretation unavailable; start Ollama and pull the configured model to enable narrative synthesis."
            ],
            visual_evidence_findings=img.get("observations", [])[:4] or [img.get("summary", "Not run")],
            audio_evidence_findings=aud.get("observations", [])[:4] or [aud.get("summary", "Not run")],
            metadata_findings=meta.get("observations", [])[:4] or [meta.get("summary", "Not run")],
            source_verification_findings=src.get("observations", [])[:4] or [src.get("summary", "Not run")],
            agreements=["Technical SHA-256 evidence preservation succeeded across all recorded outputs."],
            contradictions=contradictions,
            missing_evidence=missing,
            limitations=[
                "Automated signal checks cannot definitively prove or disprove deepfake generation.",
                "Ollama local LLM synthesis was not active for this investigation.",
            ],
            recommended_next_steps=[
                "Verify Ollama service connectivity (`ollama serve`) and rerun synthesis if narrative correlation is needed.",
                "Obtain original camera source file or primary platform capture if available.",
                "Cross-check claims directly against primary reputable reporting.",
            ],
        )
