"""Image forensics analysis toolkit: ELA, JPEG ghost/quantization, noise, copy-move, EOF/LSB checks, perceptual hashing."""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


_STD_LUMA_QT = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)


def analyze_image_file(image_path: Path, output_dir: Path, prefix: str = "img") -> Dict[str, Any]:
    """
    Run non-destructive forensic signal checks on an image.
    Note: ELA and noise/compression differences are investigative indicators only, not conclusive proof.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    pil_img = Image.open(image_path)
    original_mode = pil_img.mode
    original_format = pil_img.format
    rgb_img = pil_img.convert("RGB")
    width, height = rgb_img.size

    # 1. Perceptual hashes
    hashes = {
        "ahash": str(imagehash.average_hash(rgb_img)),
        "phash": str(imagehash.phash(rgb_img)),
        "dhash": str(imagehash.dhash(rgb_img)),
        "whash": str(imagehash.whash(rgb_img)),
    }

    # 2. Error Level Analysis (ELA) - investigative visualization only
    ela_buf = BytesIO()
    rgb_img.save(ela_buf, format="JPEG", quality=90)
    ela_buf.seek(0)
    recompressed = Image.open(ela_buf).convert("RGB")
    diff_img = ImageChops.difference(rgb_img, recompressed)
    diff_arr = np.asarray(diff_img, dtype=np.float32)

    ela_mean = float(np.mean(diff_arr))
    ela_std = float(np.std(diff_arr))
    ela_p95 = float(np.percentile(diff_arr, 95))
    ela_max = float(np.max(diff_arr))

    scale = 255.0 / max(ela_max, 1.0)
    enhanced_ela = ImageEnhance.Brightness(diff_img).enhance(min(max(scale * 0.85, 6.0), 22.0))
    ela_path = output_dir / f"{prefix}_ela.png"
    enhanced_ela.save(ela_path)

    # Spatial 4x4 ELA grid variance
    gray_ela = np.mean(diff_arr, axis=2)
    ela_tile_means = _grid_stats(gray_ela, rows=4, cols=4, fn=np.mean)
    ela_tile_cv = float(np.std(ela_tile_means) / max(np.mean(ela_tile_means), 1e-6))

    # 3. OpenCV array for noise, edges, JPEG blockiness, and copy-move checks
    bgr = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Noise residual via 3x3 median filter difference
    median = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    noise_residual = gray - median
    noise_std = float(np.std(noise_residual))
    noise_tile_stds = _grid_stats(noise_residual, rows=4, cols=4, fn=np.std)
    noise_tile_cv = float(np.std(noise_tile_stds) / max(np.mean(noise_tile_stds), 1e-6))

    # Boundary / edge / blockiness check
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blockiness_ratio = _estimate_jpeg_blockiness(gray)

    # 3b. JPEG quantization & multi-quality JPEG Ghost check
    qt_info = _analyze_jpeg_quantization(pil_img)
    ghost_info = _run_jpeg_ghost(rgb_img)

    # 3c. File structure / trailing bytes after EOF & LSB bit-plane visualization
    eof_info = _inspect_file_structure_and_eof(image_path, original_format)
    lsb_info, lsb_path = _analyze_lsb_plane(rgb_img, output_dir, prefix)

    # 4. Copy-move candidate detection via ORB keypoints (with AKAZE fallback for smoother regions)
    copy_move_detector = "ORB"
    copy_move_result, overlay_img = _detect_copy_move_orb(bgr)
    if copy_move_result["candidate_clusters"] == 0:
        akaze_result, akaze_overlay = _detect_copy_move_akaze(bgr)
        if akaze_result["candidate_clusters"] > 0:
            copy_move_result = akaze_result
            overlay_img = akaze_overlay
            copy_move_detector = "AKAZE"

    suspicious_overlay_path: str | None = None
    if overlay_img is not None:
        overlay_file = output_dir / f"{prefix}_suspicious_regions.png"
        cv2.imwrite(str(overlay_file), overlay_img)
        suspicious_overlay_path = str(overlay_file)

    # Compile suspicious regions & investigative indicators
    suspicious_regions: List[Dict[str, Any]] = []
    indicators: List[Dict[str, Any]] = []
    observations: List[str] = [
        f"Image dimensions: {width}x{height} px (source format={original_format or 'unknown'}, mode={original_mode}).",
        f"Perceptual pHash={hashes['phash']}, dHash={hashes['dhash']}.",
        f"ELA residual mean={ela_mean:.2f}, std={ela_std:.2f}, 95th-pct={ela_p95:.2f}, spatial-tile-CV={ela_tile_cv:.2f}; JPEG Ghost best-quality={ghost_info['jpeg_ghost_best_quality']}.",
        f"High-frequency noise residual std={noise_std:.2f}, spatial-tile-CV={noise_tile_cv:.2f}; Laplacian sharpness={laplacian_var:.1f}.",
        f"File structure check: trailing bytes after EOF={eof_info['trailing_bytes_after_eof']}; LSB bit-1 ratio={lsb_info['lsb_ones_ratio']:.4f}.",
    ]
    if qt_info["estimated_jpeg_quality"] is not None:
        observations.append(
            f"JPEG quantization tables={qt_info['quantization_table_count']}, estimated quality~{qt_info['estimated_jpeg_quality']}."
        )

    if ela_tile_cv > 0.65 and ela_mean > 1.5:
        indicators.append(
            {
                "type": "ela_spatial_variance",
                "severity": "moderate",
                "value": round(ela_tile_cv, 3),
                "description": (
                    "Localized differences in Error Level Analysis residuals across image regions. "
                    "May reflect regional editing, text overlays, or differential JPEG compression."
                ),
            }
        )
        suspicious_regions.extend(_top_anomalous_grid_regions(gray_ela, width, height, reason="Elevated localized ELA residual"))

    if noise_tile_cv > 0.60 and noise_std > 1.0:
        indicators.append(
            {
                "type": "noise_inconsistency",
                "severity": "moderate",
                "value": round(noise_tile_cv, 3),
                "description": (
                    "Spatial variation in high-frequency noise floor across image tiles. "
                    "Can occur from compositing, selective smoothing, or varying scene texture/lighting."
                ),
            }
        )

    if blockiness_ratio > 1.45:
        indicators.append(
            {
                "type": "block_boundary_discontinuity",
                "severity": "low",
                "value": round(blockiness_ratio, 3),
                "description": (
                    "Elevated 8x8 block-boundary gradient ratio, consistent with strong JPEG compression or re-encoding."
                ),
            }
        )

    if copy_move_result["candidate_clusters"] > 0:
        indicators.append(
            {
                "type": "copy_move_similarity",
                "severity": "elevated" if copy_move_result["geometric_inliers"] >= 20 else "moderate",
                "value": copy_move_result["distant_match_pairs"],
                "description": (
                    f"Found {copy_move_result['geometric_inliers']} geometrically consistent {copy_move_detector} feature matches "
                    "between distant regions. This is a copy-move candidate, not proof; repeated natural patterns "
                    "can still produce matches."
                ),
            }
        )
        suspicious_regions.extend(copy_move_result["regions"])

    if eof_info["trailing_bytes_after_eof"] > 0:
        indicators.append(
            {
                "type": "eof_trailing_data",
                "severity": "moderate",
                "value": eof_info["trailing_bytes_after_eof"],
                "description": (
                    f"Detected {eof_info['trailing_bytes_after_eof']} byte(s) appended after the image EOF marker "
                    f"({eof_info['eof_marker']}). Trailing data can indicate appended payloads, metadata wrappers, or file-hiding."
                ),
            }
        )

    is_lossless = (original_format or "").upper() in {"PNG", "BMP", "TIFF"}
    if is_lossless and lsb_info["lsb_adjacent_transition_rate"] > 0.485 and 0.48 <= lsb_info["lsb_ones_ratio"] <= 0.52:
        indicators.append(
            {
                "type": "lsb_high_entropy_pattern",
                "severity": "low",
                "value": round(lsb_info["lsb_adjacent_transition_rate"], 4),
                "description": (
                    "Lossless image exhibits near-uniform 50/50 LSB bit-plane transitions. "
                    "This can result from sensor noise/dithering or spatial LSB data embedding and requires specialized inspection."
                ),
            }
        )

    # Save clean original preview copy for UI if input format isn't browser-native (e.g., TIFF/BMP)
    preview_path = output_dir / f"{prefix}_preview.png"
    rgb_img.save(preview_path)

    limitations = [
        "Error Level Analysis (ELA) and JPEG Ghost highlight compression differences, which occur naturally across uniform vs textured areas and after social media re-encoding; they are NOT proof of manipulation.",
        "Noise variance and ORB/AKAZE keypoint matching can trigger on natural repetitive patterns (foliage, bricks, water) or bokeh/depth-of-field.",
        "LSB bit-plane randomness is naturally high in lossy JPEG files and noisy camera captures; LSB checks are screening signals only.",
        "No single pixel-level statistic conclusively proves or disproves image manipulation or synthetic generation.",
    ]

    return {
        "measurements": {
            "width": width,
            "height": height,
            "aspect_ratio": round(width / max(height, 1), 3),
            "source_format": original_format,
            "color_mode": original_mode,
            "hashes": hashes,
            "ela_mean": round(ela_mean, 4),
            "ela_std": round(ela_std, 4),
            "ela_p95": round(ela_p95, 4),
            "ela_max": round(ela_max, 4),
            "ela_tile_cv": round(ela_tile_cv, 4),
            "jpeg_ghost_best_quality": ghost_info["jpeg_ghost_best_quality"],
            "jpeg_ghost_min_mean": ghost_info["jpeg_ghost_min_mean"],
            "jpeg_ghost_max_tile_cv": ghost_info["jpeg_ghost_max_tile_cv"],
            "quantization_table_count": qt_info["quantization_table_count"],
            "estimated_jpeg_quality": qt_info["estimated_jpeg_quality"],
            "luma_qt_mean": qt_info["luma_qt_mean"],
            "noise_residual_std": round(noise_std, 4),
            "noise_tile_cv": round(noise_tile_cv, 4),
            "laplacian_sharpness": round(laplacian_var, 2),
            "jpeg_blockiness_ratio": round(blockiness_ratio, 4),
            "copy_move_detector": copy_move_detector,
            "copy_move_distant_matches": copy_move_result["distant_match_pairs"],
            "copy_move_candidate_matches": copy_move_result["candidate_matches"],
            "copy_move_geometric_inliers": copy_move_result["geometric_inliers"],
            "trailing_bytes_after_eof": eof_info["trailing_bytes_after_eof"],
            "eof_marker": eof_info["eof_marker"],
            "structure_markers": eof_info["structure_markers"],
            "lsb_ones_ratio": lsb_info["lsb_ones_ratio"],
            "lsb_adjacent_transition_rate": lsb_info["lsb_adjacent_transition_rate"],
        },
        "observations": observations,
        "indicators": indicators,
        "suspicious_regions": suspicious_regions,
        "artifacts": {
            "preview_path": str(preview_path),
            "ela_path": str(ela_path),
            "lsb_path": str(lsb_path),
            "suspicious_regions_path": suspicious_overlay_path,
        },
        "limitations": limitations,
    }


def _grid_stats(arr: np.ndarray, rows: int, cols: int, fn) -> List[float]:
    h, w = arr.shape[:2]
    r_step = max(1, h // rows)
    c_step = max(1, w // cols)
    vals: List[float] = []
    for r in range(rows):
        for c in range(cols):
            tile = arr[r * r_step : (r + 1) * r_step, c * c_step : (c + 1) * c_step]
            if tile.size > 0:
                vals.append(float(fn(tile)))
    return vals


def _top_anomalous_grid_regions(
    gray_ela: np.ndarray,
    width: int,
    height: int,
    reason: str,
) -> List[Dict[str, Any]]:
    rows, cols = 4, 4
    r_step = max(1, height // rows)
    c_step = max(1, width // cols)
    overall_mean = float(np.mean(gray_ela))
    overall_std = float(np.std(gray_ela))
    threshold = overall_mean + 1.25 * overall_std
    regions: List[Dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            tile = gray_ela[r * r_step : (r + 1) * r_step, c * c_step : (c + 1) * c_step]
            if tile.size > 0 and float(np.mean(tile)) > threshold:
                regions.append(
                    {
                        "x": int(c * c_step),
                        "y": int(r * r_step),
                        "width": int(c_step),
                        "height": int(r_step),
                        "score": round(float(np.mean(tile)), 3),
                        "reason": reason,
                    }
                )
    return regions[:4]


def _estimate_jpeg_blockiness(gray: np.ndarray) -> float:
    h, w = gray.shape
    if h < 24 or w < 24:
        return 1.0
    v_diff = np.abs(np.diff(gray, axis=1))
    h_diff = np.abs(np.diff(gray, axis=0))

    v_cols = np.arange(v_diff.shape[1])
    v_boundary = v_diff[:, (v_cols + 1) % 8 == 0]
    v_interior = v_diff[:, (v_cols + 1) % 8 != 0]

    h_rows = np.arange(h_diff.shape[0])
    h_boundary = h_diff[(h_rows + 1) % 8 == 0, :]
    h_interior = h_diff[(h_rows + 1) % 8 != 0, :]

    boundary_mean = float((np.mean(v_boundary) + np.mean(h_boundary)) / 2.0)
    interior_mean = float((np.mean(v_interior) + np.mean(h_interior)) / 2.0)
    return boundary_mean / max(interior_mean, 1e-4)


def _analyze_jpeg_quantization(pil_img: Image.Image) -> Dict[str, Any]:
    """Inspect JPEG quantization tables and estimate closest IJG compression quality."""
    qt_map = getattr(pil_img, "quantization", None) or {}
    if not qt_map:
        return {"quantization_table_count": 0, "estimated_jpeg_quality": None, "luma_qt_mean": None}

    luma_raw = qt_map.get(0) or next(iter(qt_map.values()))
    luma_arr = np.array(luma_raw, dtype=np.float32)
    if luma_arr.size != 64:
        return {
            "quantization_table_count": len(qt_map),
            "estimated_jpeg_quality": None,
            "luma_qt_mean": round(float(np.mean(luma_arr)), 2),
        }

    # PIL quantization tables are ordered in natural 8x8 row-major order
    luma_8x8 = luma_arr.reshape(8, 8)
    best_q = None
    best_err = float("inf")
    for q in range(10, 101):
        scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
        expected = np.clip(np.floor((_STD_LUMA_QT * scale + 50.0) / 100.0), 1.0, 255.0)
        err = float(np.mean(np.abs(luma_8x8 - expected)))
        if err < best_err:
            best_err = err
            best_q = q

    return {
        "quantization_table_count": len(qt_map),
        "estimated_jpeg_quality": best_q,
        "luma_qt_mean": round(float(np.mean(luma_8x8)), 2),
    }


def _run_jpeg_ghost(rgb_img: Image.Image) -> Dict[str, Any]:
    """Compute multi-quality JPEG Ghost residuals across qualities [60, 75, 85, 95]."""
    orig_arr = np.asarray(rgb_img, dtype=np.float32)
    best_q = 95
    min_mean = float("inf")
    max_tile_cv = 0.0

    for q in (60, 75, 85, 95):
        buf = BytesIO()
        rgb_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        recomp = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
        diff = np.mean(np.abs(orig_arr - recomp), axis=2)
        mean_val = float(np.mean(diff))
        tile_means = _grid_stats(diff, rows=4, cols=4, fn=np.mean)
        tile_cv = float(np.std(tile_means) / max(np.mean(tile_means), 1e-6))
        if mean_val < min_mean:
            min_mean = mean_val
            best_q = q
        if tile_cv > max_tile_cv:
            max_tile_cv = tile_cv

    return {
        "jpeg_ghost_best_quality": best_q,
        "jpeg_ghost_min_mean": round(min_mean, 4),
        "jpeg_ghost_max_tile_cv": round(max_tile_cv, 4),
    }


def _inspect_file_structure_and_eof(image_path: Path, image_format: Optional[str]) -> Dict[str, Any]:
    """Inspect JPEG marker segments or PNG chunks and detect trailing bytes after EOF."""
    data = image_path.read_bytes()
    fmt = (image_format or image_path.suffix.lstrip(".")).upper()
    markers: List[str] = []
    trailing = 0
    eof_marker = "none"

    if fmt in {"JPEG", "JPG"} and data.startswith(b"\xff\xd8"):
        eof_marker = "FFD9 (EOI)"
        idx = 2
        n = len(data)
        markers.append("SOI")
        in_scan = False
        while idx < n - 1:
            if not in_scan:
                if data[idx] != 0xFF:
                    idx += 1
                    continue
                while idx < n and data[idx] == 0xFF:
                    idx += 1
                if idx >= n:
                    break
                marker = data[idx]
                idx += 1
                if marker == 0x00 or (0xD0 <= marker <= 0xD7):
                    continue
                if marker == 0xD9:
                    markers.append("EOI")
                    trailing = max(0, n - idx)
                    break
                if idx + 2 > n:
                    break
                seg_len = int.from_bytes(data[idx : idx + 2], "big")
                idx += seg_len
                if marker == 0xDA:
                    markers.append("SOS")
                    in_scan = True
                elif marker == 0xE0:
                    markers.append("APP0")
                elif marker == 0xE1:
                    markers.append("APP1")
                elif marker == 0xDB:
                    markers.append("DQT")
                elif marker in {0xC0, 0xC2}:
                    markers.append("SOF")
            else:
                if data[idx] == 0xFF:
                    if idx + 1 >= n:
                        break
                    nxt = data[idx + 1]
                    if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                        idx += 2
                        continue
                    if nxt == 0xD9:
                        markers.append("EOI")
                        trailing = max(0, n - (idx + 2))
                        break
                    in_scan = False
                    continue
                idx += 1
    elif fmt == "PNG" and data.startswith(b"\x89PNG\r\n\x1a\n"):
        eof_marker = "IEND"
        idx = 8
        n = len(data)
        while idx + 12 <= n:
            chunk_len = int.from_bytes(data[idx : idx + 4], "big")
            chunk_type = data[idx + 4 : idx + 8].decode("ascii", errors="replace")
            markers.append(chunk_type)
            end_pos = idx + 12 + chunk_len
            if end_pos > n:
                break
            idx = end_pos
            if chunk_type == "IEND":
                trailing = max(0, n - idx)
                break

    return {
        "trailing_bytes_after_eof": trailing,
        "eof_marker": eof_marker,
        "structure_markers": ",".join(markers[:20]) if markers else "not_parsed",
    }


def _analyze_lsb_plane(rgb_img: Image.Image, output_dir: Path, prefix: str) -> tuple[Dict[str, Any], Path]:
    """Generate RGB LSB bit-plane image and compute LSB bit ratio and spatial transition rate."""
    arr = np.asarray(rgb_img, dtype=np.uint8)
    lsb = (arr & 1).astype(np.uint8)
    lsb_vis = Image.fromarray(lsb * 255, mode="RGB")
    lsb_path = output_dir / f"{prefix}_lsb.png"
    lsb_vis.save(lsb_path)

    ones_ratio = float(np.mean(lsb))
    if lsb.shape[1] > 1:
        transitions = np.mean(lsb[:, 1:, :] != lsb[:, :-1, :])
    else:
        transitions = 0.0

    return {
        "lsb_ones_ratio": round(ones_ratio, 4),
        "lsb_adjacent_transition_rate": round(float(transitions), 4),
    }, lsb_path


def _detect_copy_move_orb(bgr: np.ndarray) -> tuple[Dict[str, Any], np.ndarray | None]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=600)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return _match_distant_keypoints(bgr, keypoints, descriptors, cv2.NORM_HAMMING, max_dist=32)


def _detect_copy_move_akaze(bgr: np.ndarray) -> tuple[Dict[str, Any], np.ndarray | None]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    akaze = cv2.AKAZE_create()
    keypoints, descriptors = akaze.detectAndCompute(gray, None)
    return _match_distant_keypoints(bgr, keypoints, descriptors, cv2.NORM_HAMMING, max_dist=48)


def _match_distant_keypoints(
    bgr: np.ndarray,
    keypoints: Any,
    descriptors: Any,
    norm_type: int,
    max_dist: int,
) -> tuple[Dict[str, Any], np.ndarray | None]:
    if descriptors is None or len(keypoints) < 12:
        return {
            "distant_match_pairs": 0,
            "candidate_matches": 0,
            "geometric_inliers": 0,
            "candidate_clusters": 0,
            "regions": [],
        }, None

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    matches = matcher.knnMatch(descriptors, descriptors, k=4)

    min_spatial_dist = max(28.0, min(bgr.shape[0], bgr.shape[1]) * 0.08)
    distant_pairs = []
    seen_pairs = set()
    for m_list in matches:
        for m in m_list:
            if m.queryIdx == m.trainIdx:
                continue
            pair_key = tuple(sorted((m.queryIdx, m.trainIdx)))
            if pair_key in seen_pairs:
                continue
            pt1 = np.array(keypoints[m.queryIdx].pt)
            pt2 = np.array(keypoints[m.trainIdx].pt)
            dist = float(np.linalg.norm(pt1 - pt2))
            if dist >= min_spatial_dist and m.distance <= max_dist:
                seen_pairs.add(pair_key)
                distant_pairs.append((m.queryIdx, m.trainIdx, pt1, pt2, m.distance))
                break

    no_candidate = {
        "distant_match_pairs": 0,
        "candidate_matches": len(distant_pairs),
        "geometric_inliers": 0,
        "candidate_clusters": 0,
        "regions": [],
    }
    if len(distant_pairs) < 8:
        return no_candidate, None

    source_points = np.float32([pair[2] for pair in distant_pairs]).reshape(-1, 1, 2)
    target_points = np.float32([pair[3] for pair in distant_pairs]).reshape(-1, 1, 2)
    _, inlier_mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, 4.0)
    if inlier_mask is None:
        return no_candidate, None

    inlier_pairs = [
        pair for pair, is_inlier in zip(distant_pairs, inlier_mask.ravel()) if is_inlier
    ]
    if len(inlier_pairs) < 8:
        no_candidate["geometric_inliers"] = len(inlier_pairs)
        return no_candidate, None

    overlay = bgr.copy()
    for _, _, pt1, pt2, _ in inlier_pairs[:30]:
        p1 = (int(pt1[0]), int(pt1[1]))
        p2 = (int(pt2[0]), int(pt2[1]))
        cv2.circle(overlay, p1, 5, (0, 255, 255), 2)
        cv2.circle(overlay, p2, 5, (255, 165, 0), 2)
        cv2.line(overlay, p1, p2, (0, 212, 255), 1)

    regions = []
    for points, reason in (
        ([pair[2] for pair in inlier_pairs], "Possible source region for geometrically consistent repeated features"),
        ([pair[3] for pair in inlier_pairs], "Possible matching region for geometrically consistent repeated features"),
    ):
        xs = [int(point[0]) for point in points]
        ys = [int(point[1]) for point in points]
        if xs and ys:
            x_min, x_max = max(0, min(xs) - 10), min(bgr.shape[1], max(xs) + 10)
            y_min, y_max = max(0, min(ys) - 10), min(bgr.shape[0], max(ys) + 10)
            regions.append(
                {
                    "x": x_min,
                    "y": y_min,
                    "width": max(1, x_max - x_min),
                    "height": max(1, y_max - y_min),
                    "score": len(inlier_pairs),
                    "reason": reason,
                }
            )

    return {
        "distant_match_pairs": len(inlier_pairs),
        "candidate_matches": len(distant_pairs),
        "geometric_inliers": len(inlier_pairs),
        "candidate_clusters": 1,
        "regions": regions,
    }, overlay
