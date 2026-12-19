from types import SimpleNamespace
from unittest.mock import patch

from backend.forensic_tools.source_tools import _evaluate_stance, verify_external_sources


def test_source_verification_extracts_page_facts_and_cue_stance():
    response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        text=(
            "<html><head><title>Scholarship announcement</title>"
            '<meta property="article:published_time" content="2026-12-01"></head>'
            "<body><p>Aurora University released an official statement confirming the scholarship award.</p></body></html>"
        ),
    )
    with patch(
        "backend.forensic_tools.source_tools.is_safe_public_url",
        return_value=(True, None),
    ), patch(
        "backend.forensic_tools.source_tools.requests.get",
        return_value=response,
    ) as mock_get:
        result = verify_external_sources(
            ["https://example.test/scholarship"],
            "Aurora University confirms scholarship award",
        )

    record = result["source_records"][0]
    assert record["fetch_status"] == "fetched"
    assert record["page_title"] == "Scholarship announcement"
    assert record["published_date"] == "2026-12-01"
    assert record["stance"] == "supporting"
    assert "university" in record["matched_terms"]
    assert mock_get.call_args.kwargs["allow_redirects"] is False


def test_source_verification_blocks_private_redirect_target():
    response = SimpleNamespace(
        status_code=302,
        headers={"location": "http://127.0.0.1:11434/api/tags"},
    )
    with patch(
        "backend.forensic_tools.source_tools.is_safe_public_url",
        side_effect=[(True, None), (False, "Loopback addresses are blocked for security.")],
    ), patch(
        "backend.forensic_tools.source_tools.requests.get",
        return_value=response,
    ) as mock_get:
        result = verify_external_sources(["https://example.test/redirect"])

    record = result["source_records"][0]
    assert record["fetch_status"] == "blocked"
    assert "Blocked URL or redirect target" in record["reliability_note"]
    assert mock_get.call_count == 1
    assert mock_get.call_args.args[0] == "https://example.test/redirect"


def test_unrelated_page_cue_does_not_determine_claim_stance():
    stance = _evaluate_stance(
        "An unrelated story described the rumor as fake. Aurora University posted an event update.",
        matched=["aurora", "university"],
        claim_keywords=["aurora", "university", "scholarship", "award"],
    )
    assert stance == "neutral"
