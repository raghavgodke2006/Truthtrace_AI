"""Tests for orchestrator, partial failure resilience, and Ollama available/unavailable modes."""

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


def test_ollama_automatically_selects_an_installed_model():
    ollama = OllamaService(base_url="http://localhost:11434", model="not-installed:latest")
    with patch("backend.services.ollama_service.requests.get") as mock_get:
        mock_get.return_value.json.return_value = {
            "models": [
                {"name": "custom-local-model:latest"},
                {"name": "gemma3:4b"},
            ]
        }
        mock_get.return_value.raise_for_status.return_value = None

        status = ollama.get_status()

        assert status["connected"] is True
        assert status["model_available"] is True
        assert status["configured_model"] == "not-installed:latest"
        assert status["active_model"] == "gemma3:4b"
        assert status["auto_selected"] is True
        assert ollama.model == "gemma3:4b"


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
        "visual_evidence_findings": ["I visually inspected the image and saw no anomalies."],
        "audio_evidence_findings": ["I listened and heard a synthetic voice."],
        "metadata_findings": ["Metadata proves the image is fraudulent."],
        "source_verification_findings": ["External sources prove the claim is false."],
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
            prior_agent_outputs={
                "image_forensics": {
                    "status": "completed",
                    "observations": ["ELA residual mean=0.24."],
                    "indicators": [{"description": "Possible repeated feature matches."}],
                },
                "audio_forensics": {
                    "status": "skipped",
                    "observations": ["No audio track exists."],
                    "indicators": [],
                },
                "metadata_analysis": {
                    "status": "completed",
                    "observations": ["SHA-256 hash matches the stored evidence hash: yes."],
                    "indicators": [],
                },
                "source_verification": {
                    "status": "completed",
                    "observations": ["No source URLs were supplied."],
                    "indicators": [],
                },
            },
        )
        agent = EvidenceSynthesizerAgent(ollama_service=mock_ollama)
        out = agent.run(ctx)
        assert out.status == "completed"
        assert out.measurements["ai_synthesis_available"] is True
        assert out.measurements["ollama_model_used"] == "llama3.1:8b"
        assert out.measurements["ollama_attempted_model"] == "llama3.1:8b"
        assert out.measurements["ollama_generation_error"] is None
        assert out.measurements["visual_evidence_findings"] == [
            "ELA residual mean=0.24.",
            "Automated indicator: Possible repeated feature matches.",
        ]
        assert out.measurements["audio_evidence_findings"] == ["No audio track exists."]
        assert out.measurements["metadata_findings"] == [
            "SHA-256 hash matches the stored evidence hash: yes."
        ]
        assert out.measurements["source_verification_findings"] == [
            "No source URLs were supplied."
        ]
        assert any(
            "did not directly inspect image pixels" in item
            for item in out.measurements["limitations"]
        )


def test_ollama_timeout_is_recorded_as_attempted_but_not_used(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    mock_ollama = OllamaService(model="qwen3.5:2b")
    timeout_error = "Ollama generation failed: read timed out after 150 seconds."

    with patch.object(
        mock_ollama,
        "get_status",
        return_value={"connected": True, "model_available": True, "error": None},
    ), patch.object(
        mock_ollama,
        "generate_json",
        return_value=(None, timeout_error),
    ):
        output = EvidenceSynthesizerAgent(ollama_service=mock_ollama).run(
            AgentContext(
                investigation_id="inv-timeout",
                evidence_id="ev-timeout",
                media_type="image",
                working_file_path=img_path,
                analysis_dir=tmp_path / "analysis",
                sha256_hash=compute_sha256(img_path),
                title="Ollama timeout test",
            )
        )

    assert output.measurements["ollama_attempted_model"] == "qwen3.5:2b"
    assert output.measurements["ollama_model_used"] is None
    assert output.measurements["ollama_generation_error"] == timeout_error
    assert output.error == timeout_error


def test_orchestrator_partial_failure_resilience(tmp_path: Path):
    """If one module crashes, all other modules and investigation persistence still succeed."""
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

    with patch(
        "backend.agents.metadata_analysis.MetadataAnalysisAgent.run",
        side_effect=RuntimeError("Simulated metadata crash"),
    ), patch(
        "backend.services.ollama_service.OllamaService.get_status",
        return_value={
            "connected": False,
            "model_available": False,
            "configured_model": "test-model",
            "active_model": "test-model",
            "error": "Disabled in tests.",
        },
    ):
        orch.run_investigation(inv_id)

    with session_scope() as db:
        inv = db.query(Investigation).filter_by(id=inv_id).first()
        agents = {a.agent_name: a for a in db.query(AgentResult).filter_by(investigation_id=inv_id).all()}
        assert inv.status == "partially_completed"
        assert agents["metadata_analysis"].status == "failed"
        assert agents["image_forensics"].status == "completed"


def test_ollama_generate_json_truncation_and_thinking_fallback():
    ollama = OllamaService(base_url="http://localhost:11434", model="qwen3.5:2b")

    with patch.object(
        ollama,
        "get_status",
        return_value={"connected": True, "model_available": True, "error": None},
    ), patch("backend.services.ollama_service.requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "done_reason": "length",
            "message": {"content": '{"overall_assessment": "low_concern"'},
        }
        parsed, err = ollama.generate_json("sys", "usr")
        assert parsed is None
        assert "truncated" in err.lower()
        assert "done_reason=length" in err
        assert mock_post.call_args.kwargs["json"]["options"]["num_predict"] >= 1600

        mock_post.return_value.json.return_value = {
            "done_reason": "stop",
            "message": {
                "content": "",
                "thinking": '{"overall_assessment": "low_concern", "confidence_level": "low", "confidence_score": 0.4, "overall_summary": "ok"}',
            },
        }
        parsed, err = ollama.generate_json("sys", "usr")
        assert err is None
        assert parsed["overall_assessment"] == "low_concern"


def test_synthesizer_accepts_streamlined_llm_json(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())

    mock_ollama = OllamaService(base_url="http://localhost:11434", model="qwen3.5:2b")
    streamlined_payload = {
        "overall_assessment": "low_concern",
        "confidence_level": "low",
        "confidence_score": "0.38",
        "overall_summary": "Concise synthesis without redundant per-module arrays.",
        "key_findings": ["ELA residual mean=0.24"],
        "observed_facts": ["SHA-256 verified"],
        "ai_interpretations": ["No strong indicators observed."],
        "agreements": ["Low anomaly profile"],
        "contradictions": [],
        "missing_evidence": ["Original camera file"],
        "limitations": ["Signal metrics are non-conclusive"],
        "recommended_next_steps": ["Check primary source"],
    }

    with patch.object(
        mock_ollama,
        "get_status",
        return_value={"connected": True, "model_available": True, "configured_model": "qwen3.5:2b"},
    ), patch.object(mock_ollama, "generate_json", return_value=(streamlined_payload, None)):
        ctx = AgentContext(
            investigation_id="inv-streamlined",
            evidence_id="ev-streamlined",
            media_type="image",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis",
            sha256_hash=compute_sha256(img_path),
            title="Streamlined JSON Test",
            prior_agent_outputs={
                "image_forensics": {
                    "status": "completed",
                    "observations": ["ELA residual mean=0.24."],
                    "indicators": [],
                },
                "audio_forensics": {"status": "skipped", "observations": ["No audio track."], "indicators": []},
                "metadata_analysis": {"status": "completed", "observations": ["SHA-256 verified."], "indicators": []},
                "source_verification": {"status": "completed", "observations": ["No URLs."], "indicators": []},
            },
        )
        out = EvidenceSynthesizerAgent(ollama_service=mock_ollama).run(ctx)

    assert out.status == "completed"
    assert out.measurements["ai_synthesis_available"] is True
    assert out.measurements["confidence_score"] == 0.38
    assert out.measurements["visual_evidence_findings"] == ["ELA residual mean=0.24."]
    assert out.measurements["audio_evidence_findings"] == ["No audio track."]
    assert out.measurements["metadata_findings"] == ["SHA-256 verified."]
    assert out.measurements["source_verification_findings"] == ["No URLs."]


def test_synthesizer_enforces_strict_assessment_alignment(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())

    mock_ollama = OllamaService(base_url="http://localhost:11434", model="qwen3.5:2b")
    understated_payload = {
        "overall_assessment": "low_concern",
        "confidence_level": "moderate",
        "confidence_score": 0.99,
        "overall_summary": "Indicators observed.",
        "key_findings": ["3 audio indicators"],
        "observed_facts": ["Signal shifts detected"],
        "ai_interpretations": ["Requires review"],
        "agreements": [],
        "contradictions": [],
        "missing_evidence": [],
        "limitations": [],
        "recommended_next_steps": [],
    }

    with patch.object(
        mock_ollama,
        "get_status",
        return_value={"connected": True, "model_available": True, "configured_model": "qwen3.5:2b"},
    ), patch.object(mock_ollama, "generate_json", return_value=(understated_payload, None)):
        # Case 1: 3 non-elevated indicators -> upgraded from low_concern to moderate_indicators_require_review
        ctx_mod = AgentContext(
            investigation_id="inv-align-mod",
            evidence_id="ev-align-mod",
            media_type="audio",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis_mod",
            sha256_hash=compute_sha256(img_path),
            title="Align Moderate",
            prior_agent_outputs={
                "audio_forensics": {
                    "status": "completed",
                    "observations": ["3 indicators"],
                    "indicators": [
                        {"type": "abrupt_energy_transitions", "severity": "moderate", "description": "a"},
                        {"type": "noise_floor_shift", "severity": "moderate", "description": "b"},
                        {"type": "digital_clipping", "severity": "low", "description": "c"},
                    ],
                },
            },
        )
        out_mod = EvidenceSynthesizerAgent(ollama_service=mock_ollama).run(ctx_mod)
        assert out_mod.measurements["overall_assessment"] == "moderate_indicators_require_review"
        assert out_mod.measurements["confidence_score"] == 0.85

        # Case 2: elevated severity indicator -> upgraded to elevated_indicators_require_review
        ctx_elev = AgentContext(
            investigation_id="inv-align-elev",
            evidence_id="ev-align-elev",
            media_type="image",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis_elev",
            sha256_hash=compute_sha256(img_path),
            title="Align Elevated",
            prior_agent_outputs={
                "metadata_analysis": {
                    "status": "completed",
                    "observations": ["Hash mismatch"],
                    "indicators": [
                        {"type": "evidence_integrity_mismatch", "severity": "elevated", "description": "mismatch"},
                    ],
                },
            },
        )
        out_elev = EvidenceSynthesizerAgent(ollama_service=mock_ollama).run(ctx_elev)
        assert out_elev.measurements["overall_assessment"] == "elevated_indicators_require_review"

    # Case 3: 0 indicators -> over-escalated assessment clamped back to low_concern
    overstated_payload = {**understated_payload, "overall_assessment": "elevated_indicators_require_review"}
    with patch.object(
        mock_ollama,
        "get_status",
        return_value={"connected": True, "model_available": True, "configured_model": "qwen3.5:2b"},
    ), patch.object(mock_ollama, "generate_json", return_value=(overstated_payload, None)):
        ctx_clean = AgentContext(
            investigation_id="inv-align-clean",
            evidence_id="ev-align-clean",
            media_type="image",
            working_file_path=img_path,
            analysis_dir=tmp_path / "analysis_clean",
            sha256_hash=compute_sha256(img_path),
            title="Align Clean",
        )
        out_clean = EvidenceSynthesizerAgent(ollama_service=mock_ollama).run(ctx_clean)
        assert out_clean.measurements["overall_assessment"] == "low_concern"


def test_deterministic_fallback_does_not_mark_expected_skipped_modality_as_missing(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(make_synthetic_jpeg_bytes())
    offline_ollama = OllamaService(base_url="http://127.0.0.1:59999", model="nonexistent:latest", timeout=2)

    ctx_img = AgentContext(
        investigation_id="inv-skip-img",
        evidence_id="ev-skip-img",
        media_type="image",
        working_file_path=img_path,
        analysis_dir=tmp_path / "analysis_skip_img",
        sha256_hash=compute_sha256(img_path),
        title="Image Only",
        prior_agent_outputs={
            "image_forensics": {"status": "completed", "observations": ["OK"], "indicators": []},
            "audio_forensics": {"status": "skipped", "observations": ["No audio track"], "indicators": []},
            "metadata_analysis": {"status": "completed", "observations": ["OK"], "indicators": []},
            "source_verification": {"status": "completed", "observations": ["No URLs"], "indicators": []},
        },
    )
    out_img = EvidenceSynthesizerAgent(ollama_service=offline_ollama).run(ctx_img)
    assert not any("No audio track analyzed" in m for m in out_img.measurements["missing_evidence"])

    ctx_aud = AgentContext(
        investigation_id="inv-skip-aud",
        evidence_id="ev-skip-aud",
        media_type="audio",
        working_file_path=img_path,
        analysis_dir=tmp_path / "analysis_skip_aud",
        sha256_hash=compute_sha256(img_path),
        title="Audio Only",
        prior_agent_outputs={
            "image_forensics": {"status": "skipped", "observations": ["No visual frames"], "indicators": []},
            "audio_forensics": {"status": "completed", "observations": ["OK"], "indicators": []},
            "metadata_analysis": {"status": "completed", "observations": ["OK"], "indicators": []},
            "source_verification": {"status": "completed", "observations": ["No URLs"], "indicators": []},
        },
    )
    out_aud = EvidenceSynthesizerAgent(ollama_service=offline_ollama).run(ctx_aud)
    assert not any("No visual frames analyzed" in m for m in out_aud.measurements["missing_evidence"])
