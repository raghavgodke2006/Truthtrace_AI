"""Agent 4: Source Verification Agent."""

from typing import List, Optional

from backend.agents.base import AgentContext, BaseForensicAgent
from backend.forensic_tools.source_tools import verify_external_sources
from backend.schemas.api_schemas import AgentOutputSchema


class SourceVerificationAgent(BaseForensicAgent):
    agent_name = "source_verification"
    display_name = "Source Verification Agent"

    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        logs: List[str] = []
        if not ctx.submitted_urls and not ctx.claims_text:
            logs.append("No online claims or source URLs were supplied for verification.")
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="completed",
                confidence_level="unavailable",
                summary="No online claims or external URLs were provided with this investigation.",
                observations=["No external source URLs or claims text submitted."],
                measurements={
                    "source_records": [],
                    "supporting_count": 0,
                    "contradicting_count": 0,
                    "unavailable_count": 0,
                    "cross_media_matches": [],
                },
                limitations=[
                    "External corroboration cannot be performed without user-supplied URLs or configured search integrations.",
                ],
                logs=logs,
            )

        # Retrieve perceptual hash from prior Image Forensics output if available
        evidence_phash: Optional[str] = None
        img_out = ctx.prior_agent_outputs.get("image_forensics") or {}
        if img_out:
            hashes = (img_out.get("measurements") or {}).get("hashes") or {}
            evidence_phash = hashes.get("phash")

        logs.append(f"Checking {len(ctx.submitted_urls)} submitted URL(s) against provided claim context.")
        res = verify_external_sources(
            urls=ctx.submitted_urls,
            claims_text=ctx.claims_text,
            evidence_phash=evidence_phash,
        )

        supp_n = len(res["supporting_evidence"])
        contra_n = len(res["contradictory_evidence"])
        unavail_n = len(res["unavailable_sources"])
        fetched_n = sum(1 for r in res["source_records"] if r["fetch_status"] == "fetched")

        indicators = []
        for c_item in res["contradictory_evidence"]:
            indicators.append(
                {
                    "type": "contradictory_source_cue",
                    "severity": "low",
                    "url": c_item["url"],
                    "description": (
                        f"Source '{c_item.get('page_title') or c_item['domain']}' matched claim keywords and "
                        "contradiction cues in page text; this heuristic requires review and is not fact-check confirmation."
                    ),
                }
            )

        confidence = "low" if fetched_n > 0 else "unavailable"
        logs.append(f"Source check complete: fetched={fetched_n}, supporting={supp_n}, contradicting={contra_n}, unavailable={unavail_n}.")

        return AgentOutputSchema(
            agent_name=self.agent_name,
            display_name=self.display_name,
            status="completed",
            confidence_level=confidence,
            summary=(
                f"Checked {len(res['source_records'])} URL(s): {fetched_n} retrieved, "
                f"{supp_n} with supporting cues, {contra_n} with contradicting cues, {unavail_n} unavailable. "
                "Cue labels are heuristic and do not determine whether a claim is true."
            ),
            observations=res["observations"],
            indicators=indicators,
            measurements={
                "source_records": res["source_records"],
                "supporting_count": supp_n,
                "contradicting_count": contra_n,
                "unavailable_count": unavail_n,
                "cross_media_matches": res["cross_media_matches"],
                "stance_method": "keyword_overlap_and_sentence_level_cues",
            },
            limitations=res["limitations"],
            logs=logs,
        )
