"""Metadata extraction toolkit using ExifRead, Pillow, ExifTool (if available), and FFprobe/PyAV."""

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional

import exifread
import imagehash
from PIL import Image

from backend.services.media_service import probe_media_streams, resolve_exiftool_executable
from backend.utils.security import compute_sha256


EDITING_SOFTWARE_MARKERS = (
    "photoshop", "gimp", "premiere", "after effects", "davinci", "final cut",
    "audacity", "capcut", "lightroom", "snapseed", "canva", "lavf", "handbrake",
)


def extract_comprehensive_metadata(
    file_path: Path,
    media_type: str,
    sha256_hash: str,
) -> Dict[str, Any]:
    """
    Extract file, container, codec, and EXIF metadata without classifying missing metadata as manipulation.
    """
    stat_info = file_path.stat()
    actual_sha256 = compute_sha256(file_path)
    sha256_matches = actual_sha256.lower() == sha256_hash.lower()
    exif_dict: Dict[str, Any] = {}
    exiftool_data: Dict[str, Any] = {}
    codec_info: Dict[str, Any] = {}
    extraction_errors: List[str] = []
    dimensions: Optional[str] = None
    duration_seconds: Optional[float] = None
    file_format: Optional[str] = file_path.suffix.lstrip(".").upper() or None

    # 1. Image EXIF via ExifRead & Pillow (including getexif, XMP/markers, & embedded thumbnail)
    embedded_thumb_bytes: Optional[bytes] = None
    main_phash: Optional[str] = None
    thumb_info: Dict[str, Any] = {"thumbnail_present": False}

    if media_type == "image":
        try:
            with file_path.open("rb") as f:
                tags = exifread.process_file(f, details=True)
                raw_thumb = tags.get("JPEGThumbnail")
                if isinstance(raw_thumb, (bytes, bytearray)) and len(raw_thumb) > 32:
                    embedded_thumb_bytes = bytes(raw_thumb)
                for k, v in tags.items():
                    if str(k) != "JPEGThumbnail":
                        exif_dict[str(k)] = str(v)[:300]
        except Exception as exc:
            extraction_errors.append(f"ExifRead extraction failed: {exc}")

        try:
            with Image.open(file_path) as img:
                dimensions = f"{img.width}x{img.height}"
                file_format = img.format or file_format
                main_phash = str(imagehash.phash(img.convert("RGB")))
                raw_info = img.info or {}
                for key in ("Software", "Artist", "Copyright", "DateTime", "dpi", "icc_profile", "comment", "XML:com.adobe.xmp"):
                    if key in raw_info:
                        val = raw_info[key]
                        if isinstance(val, bytes):
                            exif_dict.setdefault(key, f"<binary {len(val)} bytes>")
                        else:
                            exif_dict.setdefault(key, str(val)[:300])
                pil_exif = img.getexif()
                if pil_exif:
                    from PIL.ExifTags import TAGS
                    for tag_id, val in pil_exif.items():
                        tag_name = str(TAGS.get(tag_id, f"Tag_{tag_id}"))
                        exif_dict.setdefault(f"EXIF:{tag_name}", str(val)[:300])
        except Exception as exc:
            extraction_errors.append(f"Pillow metadata extraction failed: {exc}")

        if embedded_thumb_bytes and main_phash:
            try:
                with Image.open(BytesIO(embedded_thumb_bytes)) as t_img:
                    thumb_phash = str(imagehash.phash(t_img.convert("RGB")))
                    distance = int(
                        imagehash.hex_to_hash(main_phash) - imagehash.hex_to_hash(thumb_phash)
                    )
                    thumb_info = {
                        "thumbnail_present": True,
                        "thumbnail_dimensions": f"{t_img.width}x{t_img.height}",
                        "thumbnail_phash": thumb_phash,
                        "main_phash": main_phash,
                        "thumbnail_phash_distance": distance,
                    }
            except Exception as exc:
                thumb_info = {"thumbnail_present": True, "thumbnail_decode_error": str(exc)}

    # 2. Optional ExifTool CLI if installed
    exiftool_exe = resolve_exiftool_executable()
    if exiftool_exe:
        try:
            proc = subprocess.run(
                [exiftool_exe, "-j", "-n", str(file_path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                arr = json.loads(proc.stdout)
                if isinstance(arr, list) and arr:
                    exiftool_data = {k: str(v)[:300] for k, v in arr[0].items() if k != "SourceFile"}
            elif proc.returncode != 0:
                extraction_errors.append(f"ExifTool exited with code {proc.returncode}: {proc.stderr[:200]}")
        except Exception as exc:
            extraction_errors.append(f"ExifTool extraction failed: {exc}")

    # 3. Container & Codec probing (FFprobe or PyAV) - only for video/audio
    fmt: Dict[str, Any] = {}
    stream_summaries: List[Dict[str, Any]] = []
    if media_type in {"video", "audio"}:
        probe = probe_media_streams(file_path)
        fmt = probe.get("format", {}) or {}
        streams = probe.get("streams", []) or []
        if probe.get("_probe_backend") == "none":
            extraction_errors.append("No media metadata probe backend could read the container.")
        if fmt.get("format_name"):
            file_format = str(fmt["format_name"]).upper()
        if fmt.get("duration"):
            try:
                duration_seconds = round(float(fmt["duration"]), 3)
            except (TypeError, ValueError):
                pass

        for s in streams:
            summary = {
                "index": s.get("index"),
                "codec_type": s.get("codec_type"),
                "codec_name": s.get("codec_name"),
            }
            if s.get("codec_type") == "video":
                w, h = s.get("width"), s.get("height")
                if w and h:
                    dimensions = f"{w}x{h}"
                summary["resolution"] = f"{w}x{h}" if w and h else None
                summary["fps"] = s.get("avg_frame_rate")
                summary["pix_fmt"] = s.get("pix_fmt")
            elif s.get("codec_type") == "audio":
                summary["sample_rate"] = s.get("sample_rate")
                summary["channels"] = s.get("channels")
            stream_summaries.append(summary)

        codec_info = {
            "probe_backend": probe.get("_probe_backend", "none"),
            "format_long_name": fmt.get("format_long_name"),
            "bit_rate": fmt.get("bit_rate"),
            "tags": fmt.get("tags", {}),
            "streams": stream_summaries,
        }
    else:
        codec_info = {
            "probe_backend": "pillow+exifread" + ("+exiftool" if exiftool_exe else ""),
            "format_long_name": file_format,
            "streams": [],
        }

    # 4. Timestamp & software consistency checks (cautious, non-accusatory)
    inconsistencies: List[str] = []
    timestamps_found: Dict[str, str] = {}
    if not sha256_matches:
        inconsistencies.append(
            "SHA-256 mismatch: current evidence bytes do not match the hash recorded at intake."
        )

    for key in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime", "DateTime"):
        if key in exif_dict:
            timestamps_found[key] = exif_dict[key]
    for k, v in (fmt.get("tags") or {}).items():
        if "time" in k.lower() or "date" in k.lower():
            timestamps_found[f"Container:{k}"] = str(v)

    parsed_dates: List[tuple[str, datetime]] = []
    timezone_unknown: List[str] = []
    for label, raw_dt in timestamps_found.items():
        dt = _try_parse_dt(raw_dt)
        if dt:
            parsed_dates.append((label, dt))
            if dt.tzinfo is None:
                timezone_unknown.append(label)
            elif dt.astimezone(timezone.utc) > datetime.now(timezone.utc):
                inconsistencies.append(f"Timestamp '{label}' ({raw_dt}) is in the future relative to UTC now.")

    if len(parsed_dates) >= 2:
        # Check large discrepancy (> 24h) between original capture and digitized/modify timestamps
        orig = next((dt for lbl, dt in parsed_dates if "Original" in lbl), None)
        if orig:
            for lbl, dt in parsed_dates:
                if (
                    "Original" not in lbl
                    and (dt.tzinfo is None) == (orig.tzinfo is None)
                    and abs((dt - orig).total_seconds()) > 86400
                ):
                    inconsistencies.append(
                        f"Metadata timestamp '{lbl}' differs from DateTimeOriginal by more than 24 hours."
                    )

    software_mentions: List[str] = []
    combined_meta_text = json.dumps({**exif_dict, **exiftool_data, **(fmt.get("tags") or {})}).lower()
    for marker in EDITING_SOFTWARE_MARKERS:
        if marker in combined_meta_text:
            software_mentions.append(marker)
    if software_mentions:
        inconsistencies.append(
            f"Metadata references encoding/editing software ({', '.join(software_mentions)}). "
            "This may indicate post-processing or standard transcoding."
        )

    thumb_dist = thumb_info.get("thumbnail_phash_distance")
    if thumb_dist is not None and thumb_dist >= 12:
        inconsistencies.append(
            f"Embedded EXIF thumbnail differs significantly from main image (pHash distance={thumb_dist}), "
            "which can occur when an image is edited or cropped without regenerating its EXIF thumbnail."
        )

    has_xmp_edit_history = "xmpmm:history" in combined_meta_text or "stevt:" in combined_meta_text
    has_c2pa_manifest = "c2pa" in combined_meta_text or "jumbf" in combined_meta_text

    observations = [
        f"SHA-256 hash matches the stored evidence hash: {'yes' if sha256_matches else 'no'}.",
        f"File size: {stat_info.st_size} bytes; format={file_format or 'unknown'}; dimensions={dimensions or 'N/A'}; duration={duration_seconds if duration_seconds is not None else 'N/A'}s.",
        f"EXIF tags extracted: {len(exif_dict)} entries; container streams: {len(stream_summaries)} (backend={codec_info['probe_backend']}).",
    ]
    if timezone_unknown:
        observations.append(
            "Timezone is absent for some metadata timestamps; absolute-time checks were skipped for those values."
        )
    observations.extend(f"Metadata extraction warning: {error}" for error in extraction_errors)
    if not exif_dict and media_type == "image":
        observations.append(
            "No EXIF camera metadata present. Note: messaging apps, screenshots, and social platforms routinely strip EXIF; absence of metadata is NOT proof of tampering."
        )

    return {
        "file_format": file_format,
        "dimensions": dimensions,
        "duration_seconds": duration_seconds,
        "codec_info": codec_info,
        "exif_data": exif_dict,
        "raw_metadata": {
            "sha256_hash": actual_sha256,
            "expected_sha256_hash": sha256_hash,
            "sha256_matches_stored": sha256_matches,
            "file_size_bytes": stat_info.st_size,
            "timestamps_found": timestamps_found,
            "software_mentions": software_mentions,
            "has_xmp_edit_history": has_xmp_edit_history,
            "has_c2pa_manifest": has_c2pa_manifest,
            **thumb_info,
            "exiftool_used": bool(exiftool_exe),
            "exiftool_data": exiftool_data,
        },
        "inconsistencies": inconsistencies,
        "extraction_errors": extraction_errors,
        "observations": observations,
        "limitations": [
            "Missing or stripped EXIF/container metadata is extremely common on social media and messaging apps and must NOT be treated as evidence of manipulation.",
            "Metadata fields can be altered or stripped without modifying pixel/audio content, and vice versa.",
            "Metadata extraction warnings indicate unavailable fields, not evidence that the file was manipulated.",
        ],
    }


def _try_parse_dt(value: str) -> Optional[datetime]:
    cleaned = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(cleaned)
        return parsed
    except ValueError:
        pass

    exif_with_offset = re.fullmatch(
        r"(\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2})",
        cleaned,
    )
    if exif_with_offset:
        try:
            local_time = datetime.strptime(exif_with_offset.group(1), "%Y:%m:%d %H:%M:%S")
            offset = datetime.fromisoformat(
                f"2000-01-01T00:00:00{exif_with_offset.group(2)}"
            ).tzinfo
            return local_time.replace(tzinfo=offset)
        except ValueError:
            return None

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned[:19], fmt)
        except ValueError:
            continue
    return None
