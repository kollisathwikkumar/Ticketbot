"""Pure-Python reply validator (zero network calls).

Heuristic honesty:
- CAN catch: word-count limits, non-ASCII characters (emojis/fancy symbols),
  explicit forbidden regex patterns, unauthorized numbers adjacent to configured
  prefixes/currencies, missing required per-intent regexes, and configured
  language-marker balance.
- CANNOT catch: tone/politeness, grammatical quality, subtle policy
  contradictions outside regexes, or code-mixed words absent from
  `language_markers`.
"""

from __future__ import annotations

import re
from typing import Any


def matched_markers(text: str, markers: list[str]) -> list[str]:
    """Return distinct configured markers found as whole words/phrases in text."""
    low = text.lower()
    hits: list[str] = []
    seen: set[str] = set()
    for raw in markers:
        m = str(raw).strip().lower()
        if not m or m in seen:
            continue
        if re.search(rf"(?<!\w){re.escape(m)}(?!\w)", low):
            seen.add(m)
            hits.append(m)
    return hits


def detect_customer_languages(ticket_text: str, reply_cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Return {lang: [matched markers]} for languages present in ticket_text."""
    lang_map = reply_cfg.get("language_markers") or {}
    detected: dict[str, list[str]] = {}
    for lang, markers in lang_map.items():
        hits = matched_markers(ticket_text, markers or [])
        if hits:
            detected[str(lang)] = hits
    return detected


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def validate_reply(
    reply_text: str,
    intent: str,
    ticket_text: str,
    reply_cfg: dict[str, Any],
) -> list[str]:
    """Validate a drafted reply against config rules. Returns error strings."""
    errors: list[str] = []
    stripped = (reply_text or "").strip()
    if not stripped:
        return ["Reply is empty."]

    per_intent = (reply_cfg.get("per_intent") or {}).get(intent) or {}
    max_words = per_intent.get("max_words", reply_cfg.get("max_words"))
    if max_words is not None:
        word_count = len(stripped.split())
        if word_count > int(max_words):
            errors.append(f"Word count {word_count} exceeds max_words {int(max_words)}.")

    if reply_cfg.get("ascii_only") and not stripped.isascii():
        bad = sorted({ch for ch in stripped if ord(ch) >= 128})
        sample = "".join(bad[:6])
        errors.append(f"Non-ASCII characters found ({sample}); ascii_only is enabled.")

    for pat in reply_cfg.get("forbidden_patterns") or []:
        if re.search(str(pat), stripped):
            errors.append(f"Matched forbidden pattern: {pat}")

    for prefix, allowed in (reply_cfg.get("allowed_numbers_after") or {}).items():
        p_str = str(prefix).strip()
        if not p_str:
            continue
        allowed_vals = {float(x) for x in (allowed or [])}
        lead = r"\b" if p_str[0].isalnum() else ""
        tail = r"\b" if p_str[-1].isalnum() else ""
        num_pat = r"([\d,]+(?:\.\d+)?)"
        pats = [re.compile(rf"(?i){lead}{re.escape(p_str)}\.?\s*{num_pat}")]
        if p_str.isalpha():
            pats.append(re.compile(rf"(?i){num_pat}\s*{lead}{re.escape(p_str)}{tail}"))
        for pattern in pats:
            for match in pattern.finditer(stripped):
                num = _parse_number(match.group(1))
                if num is None or num not in allowed_vals:
                    errors.append(f"Disallowed number '{match.group(0)}' with '{p_str}'. Allowed: {allowed}")

    for pat in per_intent.get("require_all") or []:
        if not re.search(str(pat), stripped):
            errors.append(f"Intent '{intent}' missing required pattern: {pat}")

    req_any = per_intent.get("require_any") or []
    if req_any and not any(re.search(str(pat), stripped) for pat in req_any):
        errors.append(f"Intent '{intent}' matched none of require_any patterns: {req_any}")

    if reply_cfg.get("match_customer_language"):
        for lang, markers in (reply_cfg.get("language_markers") or {}).items():
            ticket_hits = matched_markers(ticket_text, markers or [])
            reply_hits = matched_markers(stripped, markers or [])
            if ticket_hits and len(reply_hits) < 2:
                errors.append(
                    f"Customer used '{lang}' markers ({', '.join(ticket_hits[:3])}); "
                    f"reply needs >=2 '{lang}' markers, found {len(reply_hits)}."
                )
            elif not ticket_hits and reply_hits:
                errors.append(
                    f"Customer used no '{lang}' markers; reply must contain 0, "
                    f"found: {', '.join(reply_hits[:3])}."
                )

    return errors
