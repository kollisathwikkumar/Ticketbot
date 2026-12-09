"""Tests for deterministic rules, LLM retries, NEEDS_REVIEW, caching, and redaction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.mock_llm import MockLLMServer, MockState
from ticketbot.classify import NEEDS_REVIEW, find_matching_rules, match_rule, run_classify
from ticketbot.config import load_config
from ticketbot.evalu import summarize_classifications
from ticketbot.io import read_csv, write_manifest
from ticketbot.llm import LLMError, call_chat_completions


def _make_project(tmp_path: Path, base_url: str, rows: list[tuple[str, str]]) -> Path:
    csv_lines = ["id,msg"] + [f'{tid},"{txt}"' for tid, txt in rows]
    (tmp_path / "tickets.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (tmp_path / "policy.txt").write_text("Policy text.\n", encoding="utf-8")
    cfg = {
        "project": "cls_test",
        "tickets": {"path": "tickets.csv", "id_column": "id", "text_column": "msg"},
        "policy_file": "policy.txt",
        "intents": [
            {"name": "payment_failed", "description": "UPI or payment debited issue"},
            {"name": "course_access", "description": "Course videos locked or access problem"},
            {"name": "stop_messages", "description": "Unsubscribe from messages"},
        ],
        "rules": [
            {
                "intent": "stop_messages",
                "match_any": ["unsubscribe", "remove my number"],
                "match_only": ["stop"],
                "filler": ["hi", "hello", "sir", "please", "pls", "thanks"],
            }
        ],
        "llm": {"base_url": base_url, "api_key_env": "MOCK_KEY", "model": "mock-m", "temperature": 0},
        "redact": {"emails": True, "phones": True},
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_rule_match_only_ignores_bare_stop_in_sentence() -> None:
    rules = [{
        "intent": "stop_messages",
        "match_any": ["unsubscribe", "remove my number"],
        "match_only": ["stop"],
        "filler": ["hi", "hello", "sir", "please", "pls", "thanks"],
    }]
    assert match_rule("Hi sir stop please", rules) == "stop_messages"
    assert match_rule("STOP!", rules) == "stop_messages"
    assert match_rule("Please remove my number now", rules) == "stop_messages"
    assert match_rule("Please do not stop my course access", rules) is None


def test_multi_rule_overlap_is_flagged_for_review(tmp_path: Path) -> None:
    (tmp_path / "tickets.csv").write_text('id,msg\nO1,"payment failed, unsubscribe"\n', encoding="utf-8")
    cfg = {
        "project": "overlap_test",
        "tickets": {"path": "tickets.csv", "id_column": "id", "text_column": "msg"},
        "intents": [
            {"name": "payment_failed", "description": "Payment failed"},
            {"name": "stop_messages", "description": "Stop"},
        ],
        "rules": [
            {"intent": "payment_failed", "match_any": ["payment failed"]},
            {"intent": "stop_messages", "match_any": ["unsubscribe"]},
        ],
        "llm": {"base_url": "http://127.0.0.1:9/v1", "api_key_env": "K", "model": "m"},
    }
    cfg_p = tmp_path / "config.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    loaded = load_config(cfg_p)
    assert find_matching_rules("payment failed, unsubscribe", cfg["rules"]) == ["payment_failed", "stop_messages"]
    res = run_classify(loaded, workers=1)
    assert res["counts"]["rule_overlaps"] == 1
    assert res["rows"][0]["rule_overlaps"] == "payment_failed,stop_messages"
    summ = summarize_classifications(loaded)
    assert len(summ["rule_overlaps"]) == 1
    assert "OVERLAPPING rule matches" in summ["report_text"]


def test_llm_429_retries_and_401_fails_fast() -> None:
    state_429 = MockState(inject_429_calls={1, 2})
    with MockLLMServer(state_429) as srv:
        txt, _ = call_chat_completions(
            {"base_url": srv.base_url, "model": "m", "temperature": 0},
            [{"role": "user", "content": "Reply with OK"}],
            "secret-key-never-logged",
            backoff_base=0.01,
        )
        assert txt == "OK"
        assert state_429.calls == 3

    state_401 = MockState(force_status=401)
    with MockLLMServer(state_401) as srv:
        with pytest.raises(LLMError, match="failed fast.*401"):
            call_chat_completions(
                {"base_url": srv.base_url, "model": "m", "temperature": 0},
                [{"role": "user", "content": "Reply with OK"}],
                "secret-key-never-logged",
                backoff_base=0.01,
            )
        assert state_401.calls == 1


def test_classify_retries_needs_review_cache_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_KEY", "super-secret-api-key-999")
    state = MockState(
        malformed_json_substrings={"TRIGGER_BAD_JSON"},
        always_invalid_intent_substrings={"TRIGGER_INVALID_FOREVER"},
    )
    rows = [
        ("T1", "Hi sir stop please"),
        ("T2", "Please do not stop my course videos locked"),
        ("T3", "TRIGGER_BAD_JSON UPI payment debited email me user@example.com phone +91 9876543210"),
        ("T4", "TRIGGER_INVALID_FOREVER weird unknown complaint"),
    ]
    with MockLLMServer(state) as srv:
        cfg_p = _make_project(tmp_path, srv.base_url, rows)
        cfg = load_config(cfg_p)
        res1 = run_classify(cfg, workers=2)
        write_manifest(cfg["_meta"]["out_dir"], "classify", cfg, res1["counts"], res1["token_usage"], res1["prompt_hashes"], res1["errors"])

        by_id = {r["id"]: r for r in res1["rows"]}
        assert by_id["T1"]["intent"] == "stop_messages" and by_id["T1"]["source"] == "rule"
        assert by_id["T2"]["intent"] == "course_access" and by_id["T2"]["source"] == "llm"
        assert by_id["T3"]["intent"] == "payment_failed" and by_id["T3"]["attempts"] == 2
        assert by_id["T4"]["intent"] == NEEDS_REVIEW and by_id["T4"]["source"] == "flagged" and by_id["T4"]["attempts"] == 3

        # Verify PII was redacted before reaching the mock LLM
        sent_text = json.dumps(state.requests)
        assert "user@example.com" not in sent_text
        assert "9876543210" not in sent_text
        assert "[EMAIL]" in sent_text and "[PHONE]" in sent_text

        # Verify API key is nowhere in out/
        for f in (tmp_path / "out").iterdir():
            assert "super-secret-api-key-999" not in f.read_text(encoding="utf-8")

        # Rerun must use cache for T2 and T3 (only T4 is uncached since it failed)
        calls_before = state.calls
        res2 = run_classify(cfg, workers=2)
        assert res2["counts"]["cache_hits"] == 2
        # T4 is retried (3 calls), T1 is rule (0), T2 & T3 are cached (0)
        assert state.calls - calls_before == 3
        assert len(read_csv(tmp_path / "out" / "classified.csv")) == 4
