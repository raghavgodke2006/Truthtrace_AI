"""Tests for multi-agent orchestrator, partial agent failure resilience, and Ollama available/unavailable modes."""

from pathlib import Path
from unittest.mock import patch

from backend.agents.evidence_synthesizer import EvidenceSynthesizerAgent
from backend.agents.base import AgentContext
from backend.database import session_scope
from backend.models.db_models import AgentResult, Evidence, Investigation
from backend.orchestrator.investigation_orchestrator import InvestigationOrchestrator
from backend.services.ollama_service import OllamaService
from backend.utils.security import compute_sha256
from tests.conftest import make_synthetic_jpeg_bytes


def test_ollama_unavailable_fallback(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())

    offline_ollama = OllamaService(base_url="http://127.0.0.1:59999", model="nonexistent:latest", timeout=2)
    status = offline_ollama.get_status()
    assert status["connected"] is False

    ctx = AgentContext(
        investigation_id="inv-offline",
        evidence_id="ev-offline",
        media_type="image",
        working_file_path=img_path,
        analysis_dir=tmp_path / "analysis",
        sha256_hash=compute_sha256(img_path),
        title="Offline Ollama Test",
        prior_agent_outputs={
            "image_forensics": {"status": "completed", "observations": ["ELA mean=2.1"], "indicators": [], "measurements": {}},
            "audio_forensics": {"status": "skipped", "observations": [], "indicators": [], "measurements": {}},
            "metadata_analysis": {"status": "completed", "observations": ["No EXIF"], "indicators": [], "measurements": {}},
            "source_verification": {"status": "completed", "observations": ["No URLs"], "indicators": [], "measurements": {}},
        },
    )
    agent = EvidenceSynthesizerAgent(ollama_service=offline_ollama)
    out = agent.run(ctx)
    assert out.status == "partially_completed"
    assert out.measurements["ai_synthesis_available"] is False
    assert "unavailable" in out.summary.lower()


def test_ollama_available_json_validation(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())

    mock_ollama = OllamaService(base_url="http://localhost:11434", model="llama3.1:8b")
    valid_payload = {
        "overall_assessment": "low_concern",
        "confidence_level": "low",
        "confidence_score": 0.4,
        "overall_summary": "Technical checks completed with low concern.",
        "key_findings": ["Dimensions 240x180"],
        "observed_facts": ["SHA-256 verified"],
        "ai_interpretations": ["No strong indicators observed."],
        "visual_evidence_findings": ["Uniform ELA"],
        "audio_evidence_findings": ["Skipped for still image"],
        "metadata_findings": ["No EXIF present"],
        "source_verification_findings": ["No URLs supplied"],
        "agreements": ["Consistent low anomaly profile"],
        "contradictions": [],
        "missing_evidence": ["Original camera file"],
        "limitations": ["Signal metrics are non-conclusive"],
        "recommended_next_steps": ["Check primary source"],
    }

    with patch.object(mock_ollama, "get_status", return_value={"connected": True, "model_available": True, "configured_model": "llama3.1:8b"}), \
         patch.object(mock_ollama, "generate_json", return_value=(valid_payload, None)):
        ctx = AgentContext(
            investigation_id="inv-online",
            evidence_id="ev-online",
            media_type="image",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis",
            sha256_hash=compute_sha256(img_path),
            title="Online Ollama Test",
            prior_agent_outputs={},
        )
        agent = EvidenceSynthesizerAgent(ollama_service=mock_ollama)
        out = agent.run(ctx)
        assert out.status == "completed"
        assert out.measurements["ai_synthesis_available"] is True
        assert out.measurements["ollama_model_used"] == "llama3.1:8b"


def test_orchestrator_partial_failure_resilience(tmp_path: Path):
    """If one agent crashes, all other agents and investigation persistence still succeed."""
    img_path = tmp_path / "resilience.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    sha = compute_sha256(img_path)

    inv_id = "inv-resilience-001"
    with session_scope() as db:
        db.add(Investigation(id=inv_id, title="Resilience Test", media_type="image", status="pending", user_id=1))
        db.flush()
        db.add(
            Evidence(
                id="ev-resilience-001",
                investigation_id=inv_id,
                original_filename="resilience.jpg",
                stored_filename="ev_resilience.jpg",
                stored_path=str(img_path),
                analysis_copy_path=str(img_path),
                mime_type="image/jpeg",
                media_type="image",
                file_size_bytes=img_path.stat().st_size,
                sha256_hash=sha,
                integrity_status="verified",
            )
        )

    orch = InvestigationOrchestrator()
    orch.initialize_agent_rows(inv_id)

    with patch("backend.agents.metadata_analysis.MetadataAnalysisAgent.run", side_effect=RuntimeError("Simulated metadata crash")):
        orch.run_investigation(inv_id)

    with session_scope() as db:
        inv = db.query(Investigation).filter_by(id=inv_id).first()
        agents = {a.agent_name: a for a in db.query(AgentResult).filter_by(investigation_id=inv_id).all()}
        assert inv.status == "partially_completed"
        assert agents["metadata_analysis"].status == "failed"
        assert agents["image_forensics"].status == "completed"
