"""Agent 1: Image Forensics Agent (handles standalone images and sampled video frames)."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from backend.agents.base import AgentContext, BaseForensicAgent
from backend.forensic_tools.image_tools import analyze_image_file
from backend.schemas.api_schemas import AgentOutputSchema


class ImageForensicsAgent(BaseForensicAgent):
    agent_name = "image_forensics"
    display_name = "Image Forensics Agent"

    def run(self, ctx: AgentContext) -> AgentOutputSchema:
        logs: List[str] = []
        image_dir = ctx.analysis_dir / "image_forensics"
        image_dir.mkdir(parents=True, exist_ok=True)

        if ctx.media_type == "audio":
            logs.append("Media type is audio; image forensics skipped.")
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="skipped",
                confidence_level="unavailable",
                summary="Not applicable for audio-only evidence.",
                observations=["Uploaded evidence is an audio recording; no visual frames present."],
                limitations=["Visual forensics applies only to image and video evidence."],
                logs=logs,
            )

        if ctx.media_type == "image":
            logs.append(f"Running image forensic pipeline on {ctx.working_file_path.name}.")
            res = analyze_image_file(ctx.working_file_path, image_dir, prefix="evidence")
            indicator_count = len(res["indicators"])
            confidence = "elevated" if indicator_count >= 2 else ("moderate" if indicator_count == 1 else "low")
            summary = (
                f"Completed visual forensic checks on {res['measurements']['width']}x{res['measurements']['height']} image. "
                f"Observed {indicator_count} technical indicator(s) requiring contextual review (ELA/noise/copy-move are non-conclusive)."
            )
            logs.append(f"Image analysis completed with {indicator_count} indicator(s).")
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="completed",
                confidence_level=confidence,
                summary=summary,
                observations=res["observations"],
                indicators=res["indicators"],
                measurements={
                    **res["measurements"],
                    "suspicious_regions": res["suspicious_regions"],
                },
                artifacts=res["artifacts"],
                limitations=res["limitations"],
                logs=logs,
            )

        # Video frame-level analysis
        if not ctx.sampled_frames:
            logs.append("No sampled video frames available for visual analysis.")
            return AgentOutputSchema(
                agent_name=self.agent_name,
                display_name=self.display_name,
                status="failed",
                confidence_level="unavailable",
                summary="Video frame extraction produced no readable frames.",
                error="No sampled frames available.",
                logs=logs,
            )

        logs.append(f"Analyzing {len(ctx.sampled_frames)} sampled video frame(s).")
        frame_findings: List[Dict[str, Any]] = []
        all_indicators: List[Dict[str, Any]] = []
        ela_means: List[float] = []
        noise_stds: List[float] = []
        primary_artifacts: Dict[str, Any] = {}

        for idx, frame_rec in enumerate(ctx.sampled_frames):
            frame_path = Path(frame_rec["frame_path"])
            prefix = f"frame_{frame_rec['frame_index']:06d}"
            f_res = analyze_image_file(frame_path, image_dir, prefix=prefix)
            ela_means.append(f_res["measurements"]["ela_mean"])
            noise_stds.append(f_res["measurements"]["noise_residual_std"])

            for ind in f_res["indicators"]:
                all_indicators.append(
                    {
                        **ind,
                        "frame_index": frame_rec["frame_index"],
                        "timestamp_seconds": frame_rec.get("timestamp_seconds"),
                    }
                )

            frame_findings.append(
                {
                    "frame_index": frame_rec["frame_index"],
                    "timestamp_seconds": frame_rec.get("timestamp_seconds"),
                    "thumbnail_path": frame_rec.get("thumbnail_path"),
                    "frame_path": frame_rec.get("frame_path"),
                    "ela_path": f_res["artifacts"].get("ela_path"),
                    "ela_mean": f_res["measurements"]["ela_mean"],
                    "ela_tile_cv": f_res["measurements"]["ela_tile_cv"],
                    "noise_residual_std": f_res["measurements"]["noise_residual_std"],
                    "laplacian_sharpness": f_res["measurements"]["laplacian_sharpness"],
                    "indicator_count": len(f_res["indicators"]),
                }
            )
            if idx == 0:
                primary_artifacts = dict(f_res["artifacts"])

        # Cross-frame temporal consistency check
        ela_temporal_cv = float(np.std(ela_means) / max(np.mean(ela_means), 1e-6)) if ela_means else 0.0
        noise_temporal_cv = float(np.std(noise_stds) / max(np.mean(noise_stds), 1e-6)) if noise_stds else 0.0

        observations = [
            f"Analyzed {len(frame_findings)} sampled frames across the video timeline.",
            f"Cross-frame ELA mean={np.mean(ela_means):.2f} (temporal CV={ela_temporal_cv:.2f}).",
            f"Cross-frame noise residual std={np.mean(noise_stds):.2f} (temporal CV={noise_temporal_cv:.2f}).",
        ]
        if noise_temporal_cv > 0.45:
            all_indicators.append(
                {
                    "type": "inter_frame_noise_shift",
                    "severity": "moderate",
                    "value": round(noise_temporal_cv, 3),
                    "description": (
                        "Noise residual variance shifts noticeably across sampled video frames. "
                        "Can occur due to scene cuts, camera exposure changes, bitrate spikes, or selective frame synthesis."
                    ),
                }
            )

        confidence = "elevated" if len(all_indicators) >= 4 else ("moderate" if all_indicators else "low")
        logs.append(f"Completed frame-level visual forensics with {len(all_indicators)} indicator(s).")

        return AgentOutputSchema(
            agent_name=self.agent_name,
            display_name=self.display_name,
            status="completed",
            confidence_level=confidence,
            summary=(
                f"Evaluated {len(frame_findings)} sampled video frames; detected {len(all_indicators)} "
                "frame/temporal visual indicator(s). Indicators are non-conclusive and require contextual corroboration."
            ),
            observations=observations,
            indicators=all_indicators[:25],
            measurements={
                "frames_analyzed": len(frame_findings),
                "ela_temporal_cv": round(ela_temporal_cv, 4),
                "noise_temporal_cv": round(noise_temporal_cv, 4),
                "frame_findings": frame_findings,
                "hashes": frame_findings[0] if frame_findings else {},
            },
            artifacts={
                **primary_artifacts,
                "frame_findings": frame_findings,
            },
            limitations=[
                "Sampled keyframes represent discrete points in time; transient single-frame artifacts between samples may be missed.",
                "Video compression (H.264/H.265/VP9) causes natural inter-frame quality shifts (I/P/B frames) that affect ELA and noise residuals.",
            ],
            logs=logs,
        )
