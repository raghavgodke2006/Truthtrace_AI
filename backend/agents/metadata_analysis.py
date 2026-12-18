"""Agent 3: Metadata Analysis Agent."""

from typing import List

from backend.agents.base import AgentContext, BaseForensicAgent
from backend.forensic_tools.metadata_tools import extract_comprehensive_metadata
from backend.schemas.api_schemas import AgentOutputSchema


class MetadataAnalysisAgent(BaseForensicAgent):
    agent_name = "metadata_analysis"
    display_name = "Metadata Analysis Agent"

    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        logs: List[str] = [f"Extracting EXIF, container, codec, and hash metadata for {ctx.working_file_path.name}."]
        meta = extract_comprehensive_metadata(ctx.working_file_path, ctx.media_type, ctx.sha256_hash)

        indicators = [
            {
                "type": "metadata_observation",
                "severity": "low",
                "description": item,
            }
            for item in meta["inconsistencies"]
        ]
        confidence = "moderate" if meta["inconsistencies"] else "low"

        logs.append(
            f"Metadata extraction complete: {len(meta['exif_data'])} EXIF tag(s), "
            f"{len(meta['inconsistencies'])} inconsistency note(s)."
        )

        return AgentOutputSchema(
            agent_name=self.agent_name,
            display_name=self.display_name,
            status="completed",
            confidence_level=confidence,
            summary=(
                f"Extracted format ({meta['file_format'] or 'unknown'}), dimensions ({meta['dimensions'] or 'N/A'}), "
                f"and {len(meta['exif_data'])} EXIF tag(s). "
                + (
                    f"Flagged {len(meta['inconsistencies'])} metadata note(s)."
                    if meta["inconsistencies"]
                    else "No timestamp or editing-tag inconsistencies detected in available metadata."
                )
            ),
            observations=meta["observations"],
            indicators=indicators,
            measurements={
                "file_format": meta["file_format"],
                "dimensions": meta["dimensions"],
                "duration_seconds": meta["duration_seconds"],
                "codec_info": meta["codec_info"],
                "exif_data": meta["exif_data"],
                "raw_metadata": meta["raw_metadata"],
                "inconsistencies": meta["inconsistencies"],
            },
            limitations=meta["limitations"],
            logs=logs,
        )
