"""Tests for config validation, Windows-style paths, .env loading, and UTF-8 CSV round trips."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ticketbot.config import ConfigError, clean_user_path, load_config, resolve_path
from ticketbot.io import read_csv, write_csv


def _write_minimal(proj: Path, extra: dict | None = None) -> Path:
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "tickets.csv").write_text("id,msg\n1,hello\n", encoding="utf-8")
    (proj / "policy.txt").write_text("Be polite.\n", encoding="utf-8")
    cfg = {
        "project": "demo",
        "tickets": {"path": "tickets.csv", "id_column": "id", "text_column": "msg"},
        "policy_file": "policy.txt",
        "intents": [{"name": "greet", "description": "Greeting"}],
        "llm": {"base_url": "http://127.0.0.1:9999/v1", "api_key_env": "TEST_KEY", "model": "m"},
    }
    if extra:
        cfg.update(extra)
    p = proj / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_unknown_intent_in_rule(tmp_path: Path) -> None:
    cfg_p = _write_minimal(tmp_path, {"rules": [{"intent": "nope", "match_any": ["hi"]}]})
    with pytest.raises(ConfigError, match="Unknown intent 'nope'"):
        load_config(cfg_p)


def test_unknown_intent_in_per_intent(tmp_path: Path) -> None:
    cfg_p = _write_minimal(tmp_path, {"reply": {"per_intent": {"ghost": {"max_words": 10}}}})
    with pytest.raises(ConfigError, match="Unknown intent 'ghost'"):
        load_config(cfg_p)


def test_bad_regex_rejected(tmp_path: Path) -> None:
    cfg_p = _write_minimal(tmp_path, {"reply": {"forbidden_patterns": ["[unclosed"]}})
    with pytest.raises(ConfigError, match="Invalid regex"):
        load_config(cfg_p)


def test_missing_tickets_file_rejected(tmp_path: Path) -> None:
    cfg_p = _write_minimal(tmp_path, {"tickets": {"path": "missing.csv", "id_column": "id", "text_column": "msg"}})
    with pytest.raises(ConfigError, match="Tickets file not found"):
        load_config(cfg_p)


def test_windows_style_relative_path_resolves(tmp_path: Path) -> None:
    sub = tmp_path / "data" / "nested"
    sub.mkdir(parents=True)
    csv_p = sub / "win_tickets.csv"
    csv_p.write_text("id,msg\nW1,hi\n", encoding="utf-8")
    resolved = resolve_path(tmp_path, r"data\nested\win_tickets.csv")
    assert resolved == csv_p
    cfg_p = _write_minimal(tmp_path, {"tickets": {"path": r"data\nested\win_tickets.csv", "id_column": "id", "text_column": "msg"}})
    loaded = load_config(cfg_p)
    assert loaded["_meta"]["ticket_paths"] == [csv_p]


def test_hinglish_utf8_bom_csv_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "hinglish.csv"
    rows = [{"id": "H1", "msg": "Bhai mera ₹249 payment fail hua hai — please check!"}]
    # Write with UTF-8 BOM to simulate Excel CSV export, then read and re-write
    p.write_text("\ufeffid,msg\nH1,\"Bhai mera ₹249 payment fail hua hai — please check!\"\n", encoding="utf-8")
    read_back = read_csv(p)
    assert read_back == rows
    out_p = tmp_path / "out.csv"
    write_csv(out_p, read_back, ["id", "msg"])
    assert read_csv(out_p) == rows


def test_dotenv_loaded_without_overriding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOTENV_ONLY_KEY", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "from_shell")
    (tmp_path / ".env").write_text('DOTENV_ONLY_KEY="secret_from_env"\nEXISTING_KEY=from_file\n', encoding="utf-8")
    cfg_p = _write_minimal(tmp_path)
    load_config(cfg_p)
    import os
    assert os.environ["DOTENV_ONLY_KEY"] == "secret_from_env"
    assert os.environ["EXISTING_KEY"] == "from_shell"


def test_clean_user_path_handles_drag_and_drop_quotes_and_escapes(tmp_path: Path) -> None:
    target = tmp_path / "support_messages_200 (1).csv"
    target.write_text("id,msg\n1,hi\n", encoding="utf-8")
    assert clean_user_path(f"'{target}'") == str(target)
    assert clean_user_path(f'"{target}"') == str(target)
    escaped = str(target).replace(" ", r"\ ").replace("(", r"\(").replace(")", r"\)")
    assert clean_user_path(escaped) == str(target)
    assert resolve_path(tmp_path, f"'{target}'") == target
