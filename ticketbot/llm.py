"""Isolated OpenAI-compatible /chat/completions client over stdlib urllib."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .security import is_loopback_host, sanitize_messages, sanitize_text, validate_llm_url

_RESERVED_BODY_KEYS = {"model", "messages", "temperature", "max_tokens"}


class LLMError(RuntimeError):
    """Raised on unrecoverable or exhausted LLM API calls."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise LLMError(f"LLM API redirect blocked (HTTP {code}) to prevent credential forwarding.")


def _extract_usage(payload: dict[str, Any]) -> dict[str, int]:
    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = usage.get("cached_tokens", usage.get("cache_read_input_tokens", 0))
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int(cached or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def call_chat_completions(
    llm_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    api_key: str,
    max_tokens_override: int | None = None,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    timeout: float = 60.0,
    security_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, int]]:
    """Call an OpenAI-compatible /chat/completions endpoint with outbound security filtering.

    Swap this single function to adapt ticketbot to a non-OpenAI provider SDK.
    """
    base_url = str(llm_cfg["base_url"]).rstrip("/")
    parsed_url = validate_llm_url(base_url)
    url = f"{base_url}/chat/completions"

    safe_messages, _ = sanitize_messages(messages, security_cfg=security_cfg, extra_secrets=[api_key])
    body: dict[str, Any] = {}
    extra = llm_cfg.get("extra_body")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k not in _RESERVED_BODY_KEYS:
                body[k] = v

    body["model"] = llm_cfg["model"]
    body["messages"] = safe_messages
    body["temperature"] = llm_cfg.get("temperature", 0)
    max_tokens = max_tokens_override if max_tokens_override is not None else llm_cfg.get("max_tokens")
    if max_tokens is not None:
        body["max_tokens"] = int(max_tokens)

    raw_body = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    handlers: list[Any] = [_NoRedirectHandler()]
    if is_loopback_host(parsed_url.hostname):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_resp)
            choices = data.get("choices") or []
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict) or "message" not in choices[0]:
                safe_preview, _ = sanitize_text(repr(data)[:200], extra_secrets=[api_key])
                raise LLMError(f"Malformed LLM response: missing choices[0].message ({safe_preview})")
            content = choices[0]["message"].get("content") or ""
            return str(content), _extract_usage(data)
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")[:300]
            err_body, _ = sanitize_text(raw_err, extra_secrets=[api_key])
            if exc.code in (400, 401, 403, 404):
                raise LLMError(f"LLM API failed fast (HTTP {exc.code}): {err_body}") from exc
            if exc.code == 429 or exc.code >= 500:
                last_err = LLMError(f"LLM transient HTTP {exc.code}: {err_body}")
            else:
                raise LLMError(f"LLM API error (HTTP {exc.code}): {err_body}") from exc
        except json.JSONDecodeError as exc:
            last_err = LLMError(f"LLM returned invalid JSON: {exc}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            safe_exc, _ = sanitize_text(str(exc), extra_secrets=[api_key])
            last_err = LLMError(f"LLM network error: {safe_exc}")

        if attempt < max_retries:
            time.sleep(backoff_base * (2**attempt))

    raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {last_err}")
