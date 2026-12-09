"""Outbound security, URL validation, and PII filtering layer before external LLMs."""

from __future__ import annotations

import ipaddress
import re
import urllib.parse
from collections import Counter
from typing import Any

# Ordered from most specific to most general so nested tokens are masked cleanly.
PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SECRET", re.compile(
        r"(?:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        r"|(?:Bearer\s+)[A-Za-z0-9._\-]{16,}"
        r"|(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|gh[pou]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|xox[bp]-[A-Za-z0-9-]{16,}|glpat-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16}"
        r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}))"
    ), "[SECRET]"),
    ("URL_TOKEN", re.compile(
        r"https?://(?:[^\s/@]+:[^\s/@]+@[^\s<>\"']+"
        r"|[^\s<>\"']+(?:[?&#](?:token|access_token|api_key|apikey|key|auth|sig|secret|password|jwt|session|code|x-amz-security-token)=[^\s<>\"']+))",
        re.IGNORECASE,
    ), "[URL]"),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("UPI_ID", re.compile(r"(?<![\w.])[A-Za-z0-9._-]{2,}@[A-Za-z]{2,20}(?![.\w])"), "[UPI_ID]"),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"), "[CARD]"),
    ("GOV_ID", re.compile(r"\b(?:[A-Z]{5}[0-9]{4}[A-Z]|\d{3}-\d{2}-\d{4}|\d{4}\s\d{4}\s\d{4})\b"), "[GOV_ID]"),
    ("LONG_ID", re.compile(r"\b\d{11,18}\b"), "[ID_NUMBER]"),
    ("IP_ADDR", re.compile(r"(?:\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4})"), "[IP]"),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d[\d\s\-().]{7,20}\d)(?!\w)"), "[PHONE]"),
]

TAG_ESCAPE_RE = re.compile(r"</?\s*(?:TICKET|DRAFT|TICKET_STATS|POLICY)(?:\s[^>]*)?>", re.IGNORECASE)
_NESTED_QUANT_RE = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]")

DEFAULT_SECURITY: dict[str, Any] = {
    "enabled": True,
    "secrets": True,
    "emails": True,
    "upi_ids": True,
    "cards": True,
    "gov_ids": True,
    "phones": True,
    "ip_addrs": True,
    "long_ids": True,
    "url_tokens": True,
    "escape_delimiters": True,
    "custom_patterns": [],
}

_CAT_TO_FLAG = {
    "SECRET": "secrets", "EMAIL": "emails", "UPI_ID": "upi_ids",
    "CARD": "cards", "GOV_ID": "gov_ids", "PHONE": "phones",
    "IP_ADDR": "ip_addrs", "LONG_ID": "long_ids", "URL_TOKEN": "url_tokens",
}

_COMPILED_CACHE: dict[str, re.Pattern[str]] = {}


def check_safe_regex(pattern: str, ctx: str) -> re.Pattern[str]:
    """Compile a regex while rejecting oversized or nested-quantifier ReDoS patterns."""
    if len(pattern) > 500 or _NESTED_QUANT_RE.search(pattern):
        raise ValueError(f"Unsafe or overly complex regex in {ctx}: {pattern!r}")
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex in {ctx}: {pattern!r} ({exc})") from exc
    _COMPILED_CACHE[pattern] = compiled
    return compiled


def is_loopback_host(host: str | None) -> bool:
    """Return True only for localhost or loopback IPv4/IPv6 addresses."""
    if not host:
        return False
    low = host.strip().lower().strip("[]")
    if low == "localhost":
        return True
    try:
        return ipaddress.ip_address(low).is_loopback
    except ValueError:
        return False


def validate_llm_url(url: str) -> urllib.parse.ParseResult:
    """Enforce HTTPS for non-loopback endpoints and block embedded credentials or metadata IPs."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid llm.base_url (expected http/https URL): {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("llm.base_url must not embed username/password credentials.")
    host = parsed.hostname.lower().strip("[]")
    if host in {"169.254.169.254", "metadata.google.internal", "fd00:ec2::254"}:
        raise ValueError(f"Blocked metadata host in llm.base_url: {host}")
    if parsed.scheme != "https" and not is_loopback_host(host):
        raise ValueError(f"Non-loopback llm.base_url must use https:// (got {parsed.scheme}://{host}).")
    return parsed


def sanitize_url_for_log(url: str) -> str:
    """Strip any userinfo, query string, or fragment from a URL before logging."""
    p = urllib.parse.urlparse(url.strip())
    if not p.scheme or not p.hostname:
        return url
    port = f":{p.port}" if p.port else ""
    return f"{p.scheme}://{p.hostname}{port}{p.path}"


def resolve_security_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Merge default outbound security policy with config.security and legacy config.redact."""
    merged = dict(DEFAULT_SECURITY)
    if not cfg:
        return merged
    redact = cfg.get("redact")
    if isinstance(redact, dict):
        for k in ("emails", "phones"):
            if k in redact:
                merged[k] = bool(redact[k])
    sec = cfg.get("security")
    if isinstance(sec, dict):
        merged.update(sec)
    return merged


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if not (13 <= len(nums) <= 19):
        return False
    total = 0
    for idx, d in enumerate(reversed(nums)):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _valid_match(cat: str, val: str) -> bool:
    if cat == "CARD":
        return _luhn_ok(val)
    if cat == "PHONE":
        digits = sum(c.isdigit() for c in val)
        return 9 <= digits <= 16
    if cat == "IP_ADDR":
        if "." in val:
            parts = val.split(".")
            return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
        try:
            ipaddress.ip_address(val)
            return True
        except ValueError:
            return False
    return True


def scan_sensitive_counts(text: str) -> dict[str, int]:
    """Count sensitive PII/credential occurrences in text without returning raw matches."""
    counts: Counter[str] = Counter()
    working = text
    for cat, regex, placeholder in PATTERNS:
        hits = 0
        def _count_sub(m: re.Match[str]) -> str:
            nonlocal hits
            val = m.group(0)
            if not _valid_match(cat, val):
                return val
            hits += 1
            return placeholder
        working = regex.sub(_count_sub, working)
        if hits:
            counts[cat] += hits
    return dict(counts)


def sanitize_text(
    text: str,
    security_cfg: dict[str, Any] | None = None,
    extra_secrets: list[str] | None = None,
    escape_ticket_tags: bool = False,
) -> tuple[str, dict[str, int]]:
    """Filter sensitive PII, credentials, and delimiter injections before sending to an LLM."""
    policy = dict(DEFAULT_SECURITY)
    if security_cfg:
        policy.update(security_cfg)
    counts: Counter[str] = Counter()
    out = text

    # Secrets and delimiter escapes are ALWAYS enforced regardless of PII toggle.
    for secret in extra_secrets or []:
        if secret and len(secret) >= 8 and secret in out:
            n = out.count(secret)
            out = out.replace(secret, "[SECRET]")
            counts["SECRET"] += n

    if policy.get("enabled", True):
        for cat, regex, placeholder in PATTERNS:
            flag = _CAT_TO_FLAG.get(cat)
            if flag and not policy.get(flag, True):
                continue
            def _replace(m: re.Match[str]) -> str:
                val = m.group(0)
                if not _valid_match(cat, val):
                    return val
                counts[cat] += 1
                return placeholder
            out = regex.sub(_replace, out)

        for idx, raw_pat in enumerate(policy.get("custom_patterns") or []):
            p_str = str(raw_pat)
            pat = _COMPILED_CACHE.get(p_str) or check_safe_regex(p_str, "security.custom_patterns")
            out, n = pat.subn("[REDACTED]", out)
            if n:
                counts[f"CUSTOM_{idx}"] += n

    if escape_ticket_tags and policy.get("escape_delimiters", True):
        out, n = TAG_ESCAPE_RE.subn("[TAG]", out)
        if n:
            counts["TAG_ESCAPE"] += n

    return out, dict(counts)


def sanitize_messages(
    messages: list[dict[str, str]],
    security_cfg: dict[str, Any] | None = None,
    extra_secrets: list[str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Filter untrusted messages fully and strip secrets from system prompts."""
    total: Counter[str] = Counter()
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content") or "")
        if role == "system":
            # Keep policy contact details intact in system prompts while still scrubbing runtime/API secrets.
            sys_cfg = {**DEFAULT_SECURITY, "enabled": False}
            safe_text, counts = sanitize_text(content, security_cfg=sys_cfg, extra_secrets=extra_secrets, escape_ticket_tags=False)
        else:
            safe_text, counts = sanitize_text(content, security_cfg=security_cfg, extra_secrets=extra_secrets, escape_ticket_tags=False)
        total.update(counts)
        cleaned.append({"role": role, "content": safe_text})
    return cleaned, dict(total)
