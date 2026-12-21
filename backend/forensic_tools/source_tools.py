"""Online source verification toolkit using Requests and BeautifulSoup without fabricating sources."""

from datetime import datetime, timezone
from io import BytesIO
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import imagehash
from PIL import Image
import requests

from backend.config import get_settings
from backend.utils.security import is_safe_public_url


CONTRADICTION_CUES = (
    "false", "fake", "fabricated", "debunked", "altered", "manipulated",
    "doctored", "misleading", "hoax", "satire", "deepfake", "unverified",
)
SUPPORTING_CUES = (
    "confirmed", "official", "authentic", "verified", "statement", "announced", "press release",
)


def verify_external_sources(
    urls: List[str],
    claims_text: Optional[str] = None,
    evidence_phash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieve user-provided URLs safely, extract publication metadata and excerpts,
    and compare against provided claims. Never invents or fabricates unreachable sources.
    """
    cfg = get_settings()
    cleaned_urls = [u.strip() for u in (urls or []) if u and u.strip()]
    claim_keywords = _extract_keywords(claims_text or "")

    source_records: List[Dict[str, Any]] = []
    supporting: List[Dict[str, Any]] = []
    contradicting: List[Dict[str, Any]] = []
    unavailable: List[Dict[str, Any]] = []
    cross_media_matches: List[Dict[str, Any]] = []

    headers = {
        "User-Agent": "TruthTraceAI-ForensicVerifier/1.0 (+local-investigation)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
    }

    for url in cleaned_urls[:10]:
        retrieved_at = datetime.now(timezone.utc).isoformat()
        parsed = urlparse(url)
        domain = parsed.hostname or ""

        try:
            resp, final_url, fetch_error = _get_safe_response(
                url,
                headers=headers,
                timeout=cfg.source_fetch_timeout_seconds,
            )
        except requests.RequestException as exc:
            resp, final_url, fetch_error = None, url, f"Could not retrieve source: {exc}"

        if fetch_error:
            blocked = fetch_error.startswith("Blocked")
            rec = {
                "url": url,
                "domain": urlparse(final_url).hostname or domain,
                "fetch_status": "blocked" if blocked else "unreachable",
                "http_status": resp.status_code if resp is not None else None,
                "page_title": None,
                "published_date": None,
                "stance": "unavailable",
                "reliability_note": fetch_error,
                "excerpt": None,
                "matched_terms": [],
                "retrieved_at": retrieved_at,
            }
            source_records.append(rec)
            unavailable.append(rec)
            continue

        try:
            content_type = (resp.headers.get("content-type") or "").lower()

            if resp.status_code >= 400:
                rec = {
                    "url": url,
                    "domain": domain,
                    "fetch_status": "unreachable",
                    "http_status": resp.status_code,
                    "page_title": None,
                    "published_date": None,
                    "stance": "unavailable",
                    "reliability_note": f"HTTP {resp.status_code} returned; source could not be retrieved.",
                    "excerpt": None,
                    "matched_terms": [],
                    "retrieved_at": retrieved_at,
                }
                source_records.append(rec)
                unavailable.append(rec)
                continue

            if "text" not in content_type and "html" not in content_type and "json" not in content_type:
                rec = {
                    "url": url,
                    "domain": domain,
                    "fetch_status": "fetched",
                    "http_status": resp.status_code,
                    "page_title": f"Non-HTML resource ({content_type or 'unknown'})",
                    "published_date": None,
                    "stance": "neutral",
                    "reliability_note": _assess_domain_note(final_url, urlparse(final_url).hostname or domain),
                    "excerpt": None,
                    "matched_terms": [],
                    "retrieved_at": retrieved_at,
                }
                source_records.append(rec)
                continue

            soup = BeautifulSoup(resp.text[:400_000], "html.parser")
            title = soup.title.string.strip()[:300] if soup.title and soup.title.string else None
            pub_date = _extract_published_date(soup)
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            body_text = " ".join(soup.get_text(" ", strip=True).split())
            excerpt = body_text[:600] if body_text else None

            matched = [kw for kw in claim_keywords if kw in body_text.lower()]
            stance = _evaluate_stance(body_text.lower(), matched, claim_keywords)

            # Optional perceptual hash check on images found in the retrieved page
            if evidence_phash:
                img_matches = _check_page_images_phash(soup, final_url, evidence_phash, cfg.source_fetch_timeout_seconds)
                cross_media_matches.extend(img_matches)

            rec = {
                "url": url,
                "domain": urlparse(final_url).hostname or domain,
                "fetch_status": "fetched",
                "http_status": resp.status_code,
                "page_title": title,
                "published_date": pub_date,
                "stance": stance,
                "reliability_note": _assess_domain_note(final_url, urlparse(final_url).hostname or domain),
                "excerpt": excerpt,
                "matched_terms": matched[:15],
                "retrieved_at": retrieved_at,
            }
            source_records.append(rec)
            if stance == "supporting":
                supporting.append(rec)
            elif stance == "contradicting":
                contradicting.append(rec)

        except requests.RequestException as exc:
            rec = {
                "url": url,
                "domain": domain,
                "fetch_status": "unreachable",
                "http_status": None,
                "page_title": None,
                "published_date": None,
                "stance": "unavailable",
                "reliability_note": f"Could not retrieve source: {exc}",
                "excerpt": None,
                "matched_terms": [],
                "retrieved_at": retrieved_at,
            }
            source_records.append(rec)
            unavailable.append(rec)

    observations: List[str] = []
    if not cleaned_urls:
        observations.append("No external URLs were provided by the investigator for retrieval.")
    else:
        observations.append(
            f"Evaluated {len(source_records)} supplied URL(s): "
            f"{sum(1 for r in source_records if r['fetch_status'] == 'fetched')} retrieved, "
            f"{len(unavailable)} unreachable/blocked."
        )
    if claims_text:
        observations.append(f"Extracted {len(claim_keywords)} claim keyword(s) for text comparison.")
    if cross_media_matches:
        observations.append(f"Matched perceptual hash against {len(cross_media_matches)} image(s) hosted on supplied source(s).")

    limitations = [
        "Only user-supplied public URLs were queried unless an external search integration is explicitly configured.",
        "Unreachable or blocked URLs are reported as unavailable evidence, never as supporting or contradicting evidence.",
        "Keyword overlap and sentence-level cue matching are heuristic; stance labels do not establish whether a claim is true.",
    ]

    return {
        "source_records": source_records,
        "supporting_evidence": supporting,
        "contradictory_evidence": contradicting,
        "unavailable_sources": unavailable,
        "cross_media_matches": cross_media_matches,
        "observations": observations,
        "limitations": limitations,
    }


def _extract_keywords(text: str) -> List[str]:
    stop = {
        "the", "and", "that", "this", "with", "from", "have", "were", "been",
        "they", "their", "about", "there", "which", "would", "could", "should",
        "into", "after", "before", "while", "where", "when", "what", "video", "image", "audio",
    }
    tokens = re.findall(r"[a-z0-9]{4,}", text.lower())
    unique: List[str] = []
    for tok in tokens:
        if tok not in stop and tok not in unique:
            unique.append(tok)
    return unique[:20]


def _extract_published_date(soup: BeautifulSoup) -> Optional[str]:
    selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"name": "date"}),
        ("meta", {"property": "og:updated_time"}),
    ]
    for tag_name, attrs in selectors:
        tag = soup.find(tag_name, attrs=attrs)
        if tag and tag.get("content"):
            return str(tag["content"]).strip()[:80]
    time_tag = soup.find("time")
    if time_tag:
        return (time_tag.get("datetime") or time_tag.get_text(strip=True))[:80]
    return None


def _evaluate_stance(lower_body: str, matched: List[str], claim_keywords: List[str]) -> str:
    if not claim_keywords:
        return "neutral"
    overlap_ratio = len(matched) / max(len(claim_keywords), 1)
    if overlap_ratio < 0.2:
        return "neutral"

    claim_sentences = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", lower_body)
        if any(keyword in sentence for keyword in matched)
    ]
    relevant_text = " ".join(claim_sentences)
    contradict_hits = sum(1 for cue in CONTRADICTION_CUES if cue in relevant_text)
    support_hits = sum(1 for cue in SUPPORTING_CUES if cue in relevant_text)
    if contradict_hits > support_hits and contradict_hits >= 1:
        return "contradicting"
    if overlap_ratio >= 0.4 and support_hits >= 1:
        return "supporting"
    return "neutral"


def _get_safe_response(
    url: str,
    headers: Optional[Dict[str, str]],
    timeout: int,
    max_redirects: int = 5,
):
    """Fetch a public URL while validating every redirect target before requesting it."""
    current_url = url
    visited = set()
    redirect_statuses = {301, 302, 303, 307, 308}

    for _ in range(max_redirects + 1):
        safe, reason = is_safe_public_url(current_url)
        if not safe:
            return None, current_url, f"Blocked URL or redirect target: {reason}"
        if current_url in visited:
            return None, current_url, "Redirect loop detected."
        visited.add(current_url)

        response = requests.get(
            current_url,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
        )
        if response.status_code not in redirect_statuses:
            return response, current_url, None

        location = response.headers.get("location")
        if not location:
            return response, current_url, "Redirect response did not contain a Location header."
        current_url = urljoin(current_url, location)

    return None, current_url, "Maximum redirect count exceeded."


def _assess_domain_note(url: str, domain: str) -> str:
    notes = []
    if url.startswith("https://"):
        notes.append("Served over HTTPS")
    else:
        notes.append("Served over unencrypted HTTP")
    if domain.endswith((".gov", ".edu", ".org")):
        notes.append("institutional/organization TLD (still requires editorial verification)")
    else:
        notes.append("general web domain; verify editorial independence and primary sourcing")
    return "; ".join(notes) + "."


def _check_page_images_phash(
    soup: BeautifulSoup,
    base_url: str,
    evidence_phash: str,
    timeout: int,
) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    target_hash = imagehash.hex_to_hash(evidence_phash)
    checked = 0
    for img_tag in soup.find_all("img", src=True):
        if checked >= 3:
            break
        src_url = urljoin(base_url, img_tag["src"])
        safe, _ = is_safe_public_url(src_url)
        if not safe:
            continue
        checked += 1
        try:
            r, _, fetch_error = _get_safe_response(src_url, headers=None, timeout=min(timeout, 6))
            if not fetch_error and r is not None and r.status_code == 200 and len(r.content) < 5_000_000:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                dist = int(target_hash - imagehash.phash(img))
                if dist <= 10:
                    matches.append({"image_url": src_url, "phash_distance": dist})
        except Exception:
            continue
    return matches
