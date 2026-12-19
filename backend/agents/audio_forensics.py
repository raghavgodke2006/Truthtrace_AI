"""Agent 2: Audio Forensics Agent (handles standalone audio and extracted video audio tracks)."""

from typing import List

from backend.agents.base import AgentContext, BaseForensicAgent
from backend.forensic_tools.audio_tools import analyze_audio_file
from backend.schemas.api_schemas import AgentOutputSchema


class AudioForensicsAgent(BaseForensicAgent):
    agent_name = "audio_forensics"
    display_name = "Audio Forensics Agent"

    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        logs: List[str] = []
        audio_dir = ctx.analysis_dir / "audio_forensics"
        audio_dir.mkdir(parents=True, exist_ok=True)

        if ctx.media_type == "image":
            logs.append("Media type is image; audio forensics skipped.")
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="skipped",
                confidence_level="unavailable",
                summary="Not applicable for still-image evidence.",
                observations=["Uploaded evidence is an image; no audio track exists."],
                limitations=["Audio forensics applies only to audio recordings and videos with audio streams."],
                logs=logs,
            )

        target_audio = ctx.working_file_path if ctx.media_type == "audio" else ctx.extracted_audio_path
        if not target_audio or not target_audio.exists():
            reason = ctx.video_audio_error or "No decodable audio stream was found in this video."
            logs.append(reason)
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="failed" if ctx.video_audio_error else "skipped",
                confidence_level="unavailable",
                summary=(
                    "Video audio analysis could not run within the configured processing limit."
                    if ctx.video_audio_error
                    else "Video contains no extractable audio track."
                ),
                observations=[reason],
                limitations=[
                    "Audio analysis could not be performed because preprocessing exceeded a limit or found no readable audio stream."
                ],
                error=ctx.video_audio_error,
                logs=logs,
            )

        logs.append(f"Running audio signal forensics on {target_audio.name}.")
        res = analyze_audio_file(target_audio, audio_dir, prefix="evidence")
        indicator_count = len(res["indicators"])
        confidence = "elevated" if indicator_count >= 2 else ("moderate" if indicator_count == 1 else "low")

        logs.append(f"Generated waveform/spectrogram; observed {indicator_count} acoustic indicator(s).")
        return AgentOutputSchema(
            agent_name=self.agent_name,
            display_name=self.display_name,
            status="completed",
            confidence_level=confidence,
            summary=(
                f"Analyzed {res['measurements']['duration_seconds']}s audio at "
                f"{res['measurements']['sample_rate_hz']} Hz. Observed {indicator_count} signal-level indicator(s); "
                "acoustic indicators alone do not prove voice cloning."
            ),
            observations=res["observations"],
            indicators=res["indicators"],
            measurements=res["measurements"],
            artifacts=res["artifacts"],
            limitations=res["limitations"],
            logs=logs,
        )
