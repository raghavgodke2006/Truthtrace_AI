"""ReportLab multi-page forensic PDF report generator."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.models.db_models import (
    AgentResult,
    AuditLog,
    Evidence,
    Investigation,
    InvestigationReport,
    MetadataRecord,
    SourceRecord,
)
from backend.utils.security import compute_sha256


MANDATORY_DISCLAIMER = (
    "TruthTrace AI is an investigative assistance platform. Its findings are based on available "
    "technical indicators and supporting information. Results are not conclusive proof of authenticity "
    "or manipulation and should not replace expert forensic examination."
)

NAVY = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#1e293b")
CYAN = colors.HexColor("#0891b2")
BORDER = colors.HexColor("#cbd5e1")
LIGHT_BG = colors.HexColor("#f8fafc")


def generate_investigation_pdf(db: Session, investigation_id: str) -> InvestigationReport:
    """Build a structured multi-page PDF investigation report and persist its record."""
    cfg = get_settings()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    inv: Optional[Investigation] = db.query(Investigation).filter_by(id=investigation_id).first()
    if not inv:
        raise ValueError(f"Investigation '{investigation_id}' not found.")

    evidence: Optional[Evidence] = db.query(Evidence).filter_by(investigation_id=investigation_id).first()
    agents: List[AgentResult] = db.query(AgentResult).filter_by(investigation_id=investigation_id).all()
    meta_rec: Optional[MetadataRecord] = db.query(MetadataRecord).filter_by(investigation_id=investigation_id).first()
    sources: List[SourceRecord] = db.query(SourceRecord).filter_by(investigation_id=investigation_id).all()
    audits: List[AuditLog] = (
        db.query(AuditLog)
        .filter_by(investigation_id=investigation_id)
        .order_by(AuditLog.created_at.asc())
        .all()
    )

    agent_map: Dict[str, AgentResult] = {a.agent_name: a for a in agents}
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_filename = f"TruthTrace_Report_{investigation_id[:8]}_{timestamp_tag}.pdf"
    report_path = cfg.reports_dir / report_filename

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TTTitle", parent=styles["Title"], fontSize=22, textColor=NAVY, spaceAfter=10
    )
    h1_style = ParagraphStyle(
        "TTH1", parent=styles["Heading1"], fontSize=14, textColor=CYAN, spaceBefore=12, spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "TTH2", parent=styles["Heading2"], fontSize=11, textColor=SLATE, spaceBefore=8, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "TTBody", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1e293b")
    )
    small_style = ParagraphStyle(
        "TTSmall", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#475569")
    )

    story: List[Any] = []

    # --- Cover / Header Section ---
    story.append(Paragraph("TruthTrace AI", title_style))
    story.append(Paragraph("Digital Forensics &amp; Multi-Module Evidence Investigation Report", h2_style))
    story.append(Spacer(1, 0.15 * inch))

    cover_rows = [
        ["Investigation ID", inv.id],
        ["Case Title", _esc(inv.title)],
        ["Investigation Date (UTC)", inv.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")],
        ["Investigation Status", inv.status.upper()],
        ["Media Type", inv.media_type.upper()],
        ["Overall Assessment", (inv.overall_assessment or "pending").replace("_", " ").title()],
        ["Confidence Level", f"{(inv.confidence_level or 'N/A').upper()} ({inv.confidence_score:.2f})" if inv.confidence_score is not None else (inv.confidence_level or "N/A").upper()],
        [
            "Ollama AI Model",
            inv.ollama_model_used
            or (
                f"Attempted {_esc((inv.synthesis_payload or {}).get('ollama_attempted_model'))}; "
                "non-LLM fallback used"
                if (inv.synthesis_payload or {}).get("ollama_attempted_model")
                else "Unavailable (Non-LLM Fallback Used)"
            ),
        ],
    ]
    ollama_error = (inv.synthesis_payload or {}).get("ollama_generation_error")
    if ollama_error:
        cover_rows.append(["Ollama Synthesis Result", _esc(str(ollama_error)[:500])])
    story.append(_styled_kv_table(cover_rows, col_widths=[2.0 * inch, 4.7 * inch]))
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph("Case Description &amp; Submitted Claims", h1_style))
    story.append(Paragraph(_esc(inv.description or "No case description provided."), body_style))
    if inv.claims_text:
        story.append(Spacer(1, 0.06 * inch))
        story.append(Paragraph(f"<b>Submitted Claim:</b> {_esc(inv.claims_text)}", body_style))

    story.append(Spacer(1, 0.16 * inch))
    story.append(Paragraph("Investigative Disclaimer", h2_style))
    story.append(Paragraph(f"<i>{_esc(MANDATORY_DISCLAIMER)}</i>", small_style))

    # --- Evidence & Integrity Details ---
    story.append(PageBreak())
    story.append(Paragraph("1. Evidence Details &amp; Cryptographic Integrity", h1_style))
    if evidence:
        ev_rows = [
            ["Evidence ID", evidence.id],
            ["Original Filename", _esc(evidence.original_filename)],
            ["Stored Vault Filename", _esc(evidence.stored_filename)],
            ["MIME / Media Type", f"{evidence.mime_type} ({evidence.media_type})"],
            ["File Size", f"{evidence.file_size_bytes:,} bytes"],
            ["SHA-256 Hash", evidence.sha256_hash],
            ["Integrity Status", evidence.integrity_status.upper()],
            ["Upload Timestamp", evidence.uploaded_at.strftime("%Y-%m-%d %H:%M:%S UTC")],
        ]
        story.append(_styled_kv_table(ev_rows, col_widths=[2.0 * inch, 4.7 * inch]))
    else:
        story.append(Paragraph("No evidence record linked.", body_style))

    # --- Evidence Synthesizer Summary ---
    story.append(Paragraph("2. Evidence Synthesizer Summary", h1_style))
    synth = inv.synthesis_payload or {}
    story.append(Paragraph(_esc(inv.summary_text or "Synthesis not available."), body_style))

    for section_label, key in (
        ("Observed Technical Facts", "observed_facts"),
        ("AI Interpretations", "ai_interpretations"),
        ("Supporting Evidence", "agreements"),
        ("Contradictory Evidence / Conflicts", "contradictions"),
        ("Investigation Limitations", "limitations"),
        ("Recommended Next Steps", "recommended_next_steps"),
    ):
        items = synth.get(key) or []
        if items:
            story.append(Paragraph(section_label, h2_style))
            for item in items[:10]:
                story.append(Paragraph(f"&bull; {_esc(str(item))}", body_style))

    # --- Module 1: Image Forensics ---
    story.append(Paragraph("3. Image Forensics Module Findings", h1_style))
    _append_module_section(story, agent_map.get("image_forensics"), body_style, small_style)

    # --- Module 2: Audio Forensics ---
    story.append(Paragraph("4. Audio Forensics Module Findings", h1_style))
    _append_module_section(story, agent_map.get("audio_forensics"), body_style, small_style)

    # --- Module 3: Metadata Analysis ---
    story.append(Paragraph("5. Metadata Analysis Findings", h1_style))
    _append_module_section(story, agent_map.get("metadata_analysis"), body_style, small_style, include_artifacts=False)
    if meta_rec:
        meta_rows = [
            ["Format", str(meta_rec.file_format or "N/A")],
            ["Dimensions", str(meta_rec.dimensions or "N/A")],
            ["Duration", f"{meta_rec.duration_seconds}s" if meta_rec.duration_seconds is not None else "N/A"],
            ["EXIF Tags Extracted", str(len(meta_rec.exif_data or {}))],
            ["Metadata Notes", "; ".join(meta_rec.inconsistencies or []) or "None flagged"],
        ]
        story.append(Spacer(1, 0.08 * inch))
        story.append(_styled_kv_table(meta_rows, col_widths=[2.0 * inch, 4.7 * inch]))

    # --- Module 4: Source Verification ---
    story.append(Paragraph("6. Source Verification Findings", h1_style))
    _append_module_section(story, agent_map.get("source_verification"), body_style, small_style, include_artifacts=False)
    if sources:
        src_table = [["URL / Domain", "Fetch Status", "Stance", "Title / Note"]]
        for s in sources[:12]:
            src_table.append(
                [
                    _esc((s.domain or s.url)[:32]),
                    _esc(s.fetch_status),
                    _esc(s.stance),
                    _esc((s.page_title or s.reliability_note or "")[:65]),
                ]
            )
        story.append(Spacer(1, 0.08 * inch))
        story.append(_styled_grid_table(src_table, col_widths=[1.7 * inch, 1.0 * inch, 1.0 * inch, 3.0 * inch]))

    # --- Chain of Custody ---
    story.append(PageBreak())
    story.append(Paragraph("7. Chain-of-Custody &amp; Audit Summary", h1_style))
    custody_rows = [["Timestamp (UTC)", "Event Type", "Actor", "Details"]]
    for log in audits[:40]:
        detail_str = ", ".join(f"{k}={v}" for k, v in (log.details or {}).items())[:85]
        custody_rows.append(
            [
                log.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                _esc(log.event_type),
                _esc(log.actor),
                _esc(detail_str),
            ]
        )
    story.append(_styled_grid_table(custody_rows, col_widths=[1.4 * inch, 1.7 * inch, 1.0 * inch, 2.6 * inch]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(f"<i>{_esc(MANDATORY_DISCLAIMER)}</i>", small_style))

    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"TruthTrace AI Report - {inv.id}",
        author="TruthTrace AI",
    )
    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)

    report_sha = compute_sha256(report_path)
    report_size = report_path.stat().st_size

    import uuid
    rep = InvestigationReport(
        id=str(uuid.uuid4()),
        investigation_id=investigation_id,
        file_path=str(report_path),
        file_size_bytes=report_size,
        sha256_hash=report_sha,
    )
    db.add(rep)
    db.flush()
    return rep


def _append_module_section(
    story: List[Any],
    module: Optional[AgentResult],
    body_style: ParagraphStyle,
    small_style: ParagraphStyle,
    include_artifacts: bool = True,
) -> None:
    if not module:
        story.append(Paragraph("Module record not found.", body_style))
        return
    story.append(
        Paragraph(
            f"<b>Status:</b> {_esc(module.status.upper())} | <b>Confidence:</b> {_esc((module.confidence_level or 'N/A').upper())}",
            small_style,
        )
    )
    story.append(Paragraph(_esc(module.summary or "No summary recorded."), body_style))
    out = module.output_json or {}
    for obs in (out.get("observations") or [])[:6]:
        story.append(Paragraph(f"&bull; {_esc(str(obs))}", body_style))
    for ind in (out.get("indicators") or [])[:6]:
        story.append(Paragraph(f"<i>Indicator [{_esc(str(ind.get('type', 'note')))}]:</i> {_esc(str(ind.get('description', '')))}", small_style))

    if include_artifacts:
        arts = out.get("artifacts") or {}
        for label, key in (
            ("ELA Visualization", "ela_path"),
            ("LSB Bit-Plane Visualization", "lsb_path"),
            ("Suspicious Regions Overlay", "suspicious_regions_path"),
            ("Audio Waveform", "waveform_path"),
            ("Audio Spectrogram", "spectrogram_path"),
        ):
            img_p = arts.get(key)
            if img_p and Path(img_p).exists():
                try:
                    story.append(Spacer(1, 0.08 * inch))
                    story.append(Paragraph(f"<b>{label}</b>", small_style))
                    story.append(RLImage(img_p, width=5.6 * inch, height=2.2 * inch, kind="proportional"))
                except Exception:
                    pass


def _styled_kv_table(rows: List[List[str]], col_widths: List[float]) -> Table:
    data = [[Paragraph(f"<b>{r[0]}</b>", getSampleStyleSheet()["BodyText"]), Paragraph(str(r[1]), getSampleStyleSheet()["BodyText"])] for r in rows]
    t = Table(data, colWidths=col_widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def _styled_grid_table(rows: List[List[str]], col_widths: List[float]) -> Table:
    styles = getSampleStyleSheet()
    formatted = []
    for i, r in enumerate(rows):
        formatted.append(
            [Paragraph(f"<b>{c}</b>" if i == 0 else str(c), styles["BodyText"]) for c in r]
        )
    t = Table(formatted, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.65 * inch, 0.4 * inch, "TruthTrace AI — Confidential Digital Forensics Report")
    canvas.drawRightString(A4[0] - 0.65 * inch, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
