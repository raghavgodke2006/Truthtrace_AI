"""Pydantic schemas for API payloads and structured forensic module outputs."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AgentOutputSchema(BaseModel):
    """Canonical structured JSON envelope returned by every forensic module."""

    agent_name: str
    display_name: str
    status: str  # completed | partially_completed | failed | skipped
    confidence_level: str = "low"  # low | moderate | elevated | unavailable
    summary: str
    observations: List[str] = Field(default_factory=list)
    indicators: List[Dict[str, Any]] = Field(default_factory=list)
    measurements: Dict[str, Any] = Field(default_factory=dict)
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    logs: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class SynthesizerOutputSchema(BaseModel):
    """Validated JSON schema for Evidence Synthesizer Module output."""

    overall_assessment: str
    confidence_level: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    overall_summary: str
    key_findings: List[str] = Field(default_factory=list)
    observed_facts: List[str] = Field(default_factory=list)
    ai_interpretations: List[str] = Field(default_factory=list)
    visual_evidence_findings: List[str] = Field(default_factory=list)
    audio_evidence_findings: List[str] = Field(default_factory=list)
    metadata_findings: List[str] = Field(default_factory=list)
    source_verification_findings: List[str] = Field(default_factory=list)
    agreements: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    recommended_next_steps: List[str] = Field(default_factory=list)


class InvestigationCreateResponse(BaseModel):
    investigation_id: str
    evidence_id: str
    status: str
    media_type: str
    sha256_hash: str
    message: str


class AgentStatusDTO(BaseModel):
    agent_name: str
    display_name: str
    status: str
    confidence_level: Optional[str] = None
    summary: Optional[str] = None
    output_json: Optional[Dict[str, Any]] = None
    logs: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    attempts: int = 0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[int] = None


class EvidenceDTO(BaseModel):
    id: str
    investigation_id: str
    original_filename: str
    stored_filename: str
    mime_type: str
    media_type: str
    file_size_bytes: int
    sha256_hash: str
    integrity_status: str
    last_verified_at: datetime
    uploaded_at: datetime


class InvestigationDetailDTO(BaseModel):
    id: str
    title: str
    description: Optional[str] = None
    claims_text: Optional[str] = None
    submitted_urls: List[str] = Field(default_factory=list)
    media_type: str
    status: str
    job_status: Optional[str] = None
    job_error: Optional[str] = None
    overall_assessment: Optional[str] = None
    confidence_level: Optional[str] = None
    confidence_score: Optional[float] = None
    suspicious_indicator_count: int = 0
    summary_text: Optional[str] = None
    synthesis_payload: Optional[Dict[str, Any]] = None
    ai_synthesis_available: bool = False
    ollama_model_used: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
    evidence: Optional[EvidenceDTO] = None
    agents: List[AgentStatusDTO] = Field(default_factory=list)
    metadata_records: List[Dict[str, Any]] = Field(default_factory=list)
    source_records: List[Dict[str, Any]] = Field(default_factory=list)
    reports: List[Dict[str, Any]] = Field(default_factory=list)
    audit_logs: List[Dict[str, Any]] = Field(default_factory=list)
