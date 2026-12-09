"""Tests for pure reply validator and drafting retry/judge loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.mock_llm import MockLLMServer, MockState
from ticketbot.classify import run_classify
from ticketbot.config import load_config
from ticketbot.draft import run_draft
from ticketbot.validate import validate_reply


REPLY_CFG = {
    "max_words": 20,
    "ascii_only": True,
    "match_customer_language": True,
    "language_markers": {"hinglish": ["kya", "hai", "nahi", "paise"]},
    "forbidden_patterns": [r"\b(will|shall)\s+get\b.{0,25}\bjob\b"],
    "allowed_numbers_after": {"Rs": [249, 1499]},
    "per_intent": {
        "payment_failed": {"require_all": [r"5\s*-\s*7", r"(?i)transaction\s+id"]},
        "refund_request": {"require_any": [r"7\s*days", r"course\s+switch"]},
        "stop_messages": {"max_words": 8, "require_all": [r"(?i)unsubscrib"]},
    },
}


def test_validator_catches_adversarial_replies() -> None:
    # Over word limit + emoji + forbidden pattern + bad Rs price + missing require_all + wrong language
    bad = "You will get a great job 😊 Rs 999 only " + ("word " * 20)
    errs = validate_reply(bad, "payment_failed", "English only ticket", REPLY_CFG)
    joined = "\n".join(errs)
    assert "exceeds max_words" in joined
    assert "Non-ASCII" in joined
    assert "forbidden pattern" in joined
    assert "Disallowed number" in joined
    assert "missing required pattern" in joined

    # Hinglish ticket needs >=2 Hinglish markers in reply
    errs_lang = validate_reply(
        "Auto reversal takes 5-7 days, share transaction id.",
        "payment_failed",
        "Mera paise cut gaya hai",
        REPLY_CFG,
    )
    assert any("needs >=2 'hinglish' markers" in e for e in errs_lang)

    # English ticket must have 0 Hinglish markers in reply
    errs_leak = validate_reply(
        "Bhai kya hai reversal takes 5-7 days, share transaction id.",
        "payment_failed",
        "My payment failed yesterday",
        REPLY_CFG,
    )
    assert any("must contain 0" in e for e in errs_leak)

    # Per-intent max_words & require_any
    assert validate_reply("You are unsubscribed.", "stop_messages", "stop", REPLY_CFG) == []
    errs_stop = validate_reply(
        "You are unsubscribed from all future messages on our platform right now.",
        "stop_messages",
        "stop",
        REPLY_CFG,
    )
    assert any("exceeds max_words 8" in e for e in errs_stop)
    errs_any = validate_reply("Sorry we cannot help.", "refund_request", "refund please", REPLY_CFG)
    assert any("require_any" in e for e in errs_any)


def test_draft_retries_on_validator_failure_and_runs_advisory_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOCK_KEY", "k")
    (tmp_path / "tickets.csv").write_text(
        'id,msg\nD1,"BAD_FIRST_DRAFT UPI paise cut gaye hai"\nD2,"STOP"\n',
        encoding="utf-8",
    )
    (tmp_path / "policy.txt").write_text("Payment reversal takes 5-7 working days; ask for UPI transaction ID.\n", encoding="utf-8")
    cfg_data = {
        "project": "draft_test",
        "tickets": {"path": "tickets.csv", "id_column": "id", "text_column": "msg"},
        "policy_file": "policy.txt",
        "intents": [
            {"name": "payment_failed", "description": "UPI payment issue"},
            {"name": "stop_messages", "description": "Unsubscribe"},
        ],
        "rules": [{"intent": "stop_messages", "match_only": ["stop"]}],
        "reply": {
            "max_words": 59,
            "ascii_only": True,
            "match_customer_language": True,
            "language_markers": {"hinglish": ["paise", "gaye", "hai", "aap"]},
            "per_intent": {
                "payment_failed": {"require_all": [r"5\s*-\s*7", r"(?i)transaction\s+id"]},
                "stop_messages": {"max_words": 15, "require_all": [r"(?i)unsubscrib"]},
            },
        },
        "llm": {"base_url": "", "api_key_env": "MOCK_KEY", "model": "mock-m", "temperature": 0},
    }
    state = MockState(bad_draft_first_substrings={"BAD_FIRST_DRAFT"})
    with MockLLMServer(state) as srv:
        cfg_data["llm"]["base_url"] = srv.base_url
        cfg_p = tmp_path / "config.yaml"
        cfg_p.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
        cfg = load_config(cfg_p)
        run_classify(cfg, workers=2)
        d_res = run_draft(cfg, auto_pick=2, judge=True)

        assert d_res["counts"] == {"drafted": 2, "valid": 2, "invalid": 0}
        assert d_res["drafts"]["D1"]["attempts"] == 2
        assert d_res["drafts"]["D1"]["valid"] is True
        assert d_res["drafts"]["D1"]["advisory_judge"].startswith("ADVISORY (never overrides code validator):")
