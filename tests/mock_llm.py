"""Local OpenAI-compatible mock /chat/completions server with fault injection."""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import yaml


class MockState:
    def __init__(
        self,
        inject_429_calls: set[int] | None = None,
        force_status: int | None = None,
        malformed_json_substrings: set[str] | None = None,
        always_invalid_intent_substrings: set[str] | None = None,
        bad_draft_first_substrings: set[str] | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.requests: list[dict[str, Any]] = []
        self.inject_429_calls = inject_429_calls or set()
        self.force_status = force_status
        self.malformed_json_substrings = malformed_json_substrings or set()
        self.always_invalid_intent_substrings = always_invalid_intent_substrings or set()
        self.bad_draft_first_substrings = bad_draft_first_substrings or set()


def _extract_ticket(messages: list[dict[str, str]]) -> str:
    for msg in messages:
        if msg.get("role") == "system":
            continue
        m = re.search(r"<TICKET>\s*(.*?)\s*</TICKET>", msg.get("content", ""), re.DOTALL)
        if m:
            return m.group(1).strip()
    return ""


def _parse_intents(sys_prompt: str) -> list[tuple[str, str]]:
    intents: list[tuple[str, str]] = []
    for line in sys_prompt.splitlines():
        m = re.match(r"^- ([A-Za-z0-9_.-]+):\s*(.+)$", line.strip())
        if m:
            intents.append((m.group(1), m.group(2)))
    return intents


def _generic_classify(sys_prompt: str, ticket: str) -> str:
    intents = _parse_intents(sys_prompt)
    if not intents:
        return json.dumps({"intent": "unknown"})
    low_t = ticket.lower()
    t_words = set(re.findall(r"[a-z0-9]+", low_t))
    best_name, best_score = intents[0][0], -1
    for name, desc in intents:
        name_parts = set(re.findall(r"[a-z0-9]+", name.lower()))
        desc_parts = set(re.findall(r"[a-z0-9]+", desc.lower()))
        score = 3 * len(t_words & name_parts) + len(t_words & desc_parts)
        for np in name_parts:
            if len(np) >= 4 and np in low_t:
                score += 4
        if score > best_score:
            best_score = score
            best_name = name
    return json.dumps({"intent": best_name})


def _generic_policy_to_yaml(user_prompt: str) -> str:
    policy = user_prompt.split("Policy:\n", 1)[-1]
    intents: list[dict[str, Any]] = []
    for line in policy.splitlines():
        m = re.match(r"^(?:[-*]|\d+\.)\s*([a-z0-9_]+)\s*:\s*(.+)$", line.strip(), re.IGNORECASE)
        if m:
            intents.append({"name": m.group(1).lower(), "description": m.group(2).strip()})
    if not intents:
        intents = [{"name": "general_support", "description": "General customer support request"}]
    payload = {
        "intents": intents,
        "tie_breaks": ["Pick the most specific intent when multiple topics appear."],
        "rules": [],
        "reply": {"max_words": 50, "ascii_only": True, "match_customer_language": False, "forbidden_patterns": [], "allowed_numbers_after": {}, "per_intent": {}},
    }
    return yaml.safe_dump(payload, sort_keys=False)


def _generic_draft(sys_prompt: str) -> str:
    m_int = re.search(r"Classified intent:\s*(\S+)", sys_prompt)
    intent = m_int.group(1) if m_int else "general"
    lang_m = re.search(r"Customer language detected:\s*([A-Za-z0-9_]+)\s*\(([^)]+)\)", sys_prompt)
    markers = [w.strip() for w in lang_m.group(2).split(",")] if lang_m else []

    req_m = re.search(r"Intent-specific instruction:\s*(.+)", sys_prompt)
    if req_m:
        base = req_m.group(1).strip()
    elif "stop" in intent or "unsubscrib" in intent:
        base = "You have been unsubscribed."
    elif "5-7" in sys_prompt and "transaction" in sys_prompt.lower():
        base = "Auto-reversal takes 5-7 working days. Please share your transaction ID."
    else:
        base = f"Thank you for contacting support regarding {intent.replace('_', ' ')}. We are reviewing your request."

    if markers:
        m1 = markers[0]
        m2 = markers[1] if len(markers) > 1 else m1
        base = f"{m1} {m2}: {base}"
    return base


def make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.calls += 1
                call_num = state.calls
                state.requests.append(payload)

            if state.force_status is not None:
                self._send(state.force_status, {"error": {"message": f"Forced HTTP {state.force_status}"}})
                return
            if call_num in state.inject_429_calls:
                self._send(429, {"error": {"message": "Rate limited"}})
                return

            msgs: list[dict[str, str]] = payload.get("messages") or []
            sys_prompt = next((m["content"] for m in msgs if m.get("role") == "system"), "")
            user_prompt = msgs[-1].get("content", "") if msgs else ""
            ticket = _extract_ticket(msgs)
            is_retry = len(msgs) > 2

            if user_prompt.strip() == "Reply with OK":
                reply = "OK"
            elif "Extract a complete ticketbot" in sys_prompt or "Extract a ticketbot" in sys_prompt or "Given a support policy" in sys_prompt:
                reply = _generic_policy_to_yaml(user_prompt)
            elif "ADVISORY policy reviewer" in sys_prompt:
                reply = "PASS: Reply aligns with policy and keeps a polite tone."
            elif "ticket classifier" in sys_prompt.lower():
                if any(sub in ticket for sub in state.always_invalid_intent_substrings):
                    reply = json.dumps({"intent": "bogus_intent_xyz"})
                elif not is_retry and any(sub in ticket for sub in state.malformed_json_substrings):
                    reply = "not valid json at all {"
                else:
                    reply = _generic_classify(sys_prompt, ticket)
            else:
                if not is_retry and any(sub in ticket for sub in state.bad_draft_first_substrings):
                    reply = "Here is your update 😊 " + ("word " * 70)
                else:
                    reply = _generic_draft(sys_prompt)

            resp = {
                "id": f"mock-{call_num}",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 40}, "completion_tokens": 20},
            }
            self._send(200, resp)

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


class MockLLMServer:
    def __init__(self, state: MockState | None = None, host: str = "127.0.0.1", port: int = 0) -> None:
        self.state = state or MockState()
        self.server = ThreadingHTTPServer((host, port), make_handler(self.state))
        self.port = self.server.server_address[1]
        self.base_url = f"http://{host}:{self.port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "MockLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    srv = MockLLMServer(port=args.port)
    print(f"Mock OpenAI server listening on {srv.base_url}", flush=True)
    try:
        srv.server.serve_forever()
    except KeyboardInterrupt:
        srv.server.server_close()
