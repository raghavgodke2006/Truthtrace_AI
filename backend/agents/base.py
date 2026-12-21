"""Base forensic module contract and execution context."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.schemas.api_schemas import AgentOutputSchema


@dataclass
class AgentContext:
    """Immutable investigation context passed to each independent module."""

    investigation_id: str
    evidence_id: str
    media_type: str  # image | video | audio
    working_file_path: Path
    analysis_dir: Path
    sha256_hash: str
    title: str
    description: Optional[str] = None
    claims_text: Optional[str] = None
    submitted_urls: List[str] = field(default_factory=list)

    # Populated during video pre-processing pipeline
    sampled_frames: List[Dict[str, Any]] = field(default_factory=list)
    extracted_audio_path: Optional[Path] = None
    video_probe_info: Dict[str, Any] = field(default_factory=dict)
    video_audio_error: Optional[str] = None

    # Populated before Source Verification / Evidence Synthesizer
    prior_agent_outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class BaseForensicAgent(ABC):
    """Abstract base class for independent forensic modules returning structured JSON."""

    agent_name: str
    display_name: str

    @abstractmethod
    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        """Execute forensic analysis and return structured AgentOutputSchema."""
