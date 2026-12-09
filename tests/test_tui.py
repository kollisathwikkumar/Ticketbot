"""Tests for the interactive Text-Based User Interface (TUI)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.mock_llm import MockLLMServer
from ticketbot.cli import main as cli_main
from ticketbot.tui import run_tui


def test_tui_api_setup_ticket_update_policy_sync_and_run_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUI_TEST_KEY", raising=False)
    proj = tmp_path / "tui_proj"
    proj.mkdir()
    cfg_p = proj / "config.yaml"
    tickets_p = proj / "tickets.csv"
    policy_p = proj / "policy.txt"

    tickets_p.write_text(
        "ref_id,message_body\n"
        'T1,"Need billing invoice"\n'
        'T2,"Login password reset"\n',
        encoding="utf-8",
    )
    policy_p.write_text(
        "1. billing: Billing or invoice requests.\n"
        "2. login: Login or password issues.\n",
        encoding="utf-8",
    )

    with MockLLMServer() as srv:
        answers = iter([
            # [3] Configure API (Custom preset=4, base_url, model, api_key_env, extra_body, edit pricing=n, run doctor=Y)
            "3", "4", srv.base_url, "mock-tui-model", "TUI_TEST_KEY", "", "n", "y",
            # [1] Update ticket file (provide path)
            "1", str(tickets_p),
            # [2] Update policy file (provide path)
            "2", str(policy_p),
            # [5] Run full pipeline (auto_pick=2, judge=n)
            "5", "2", "n",
            # [0] Exit
            "0",
        ])
        outputs: list[str] = []

        rc = run_tui(
            cfg_p,
            input_fn=lambda _prompt: next(answers),
            secret_fn=lambda _prompt: "tui-secret-key-123",
            print_fn=lambda *args, **_kw: outputs.append(" ".join(str(a) for a in args)),
        )
        assert rc == 0
        joined = "\n".join(outputs)
        assert "[OK] API responded:" in joined
        assert "Analyzed 2 rows" in joined
        assert "Synced 2 intents: billing, login" in joined
        assert "Exported to:" in joined

        # Key stored in .env only, never in config.yaml or manifest.json
        assert "tui-secret-key-123" in (proj / ".env").read_text(encoding="utf-8")
        assert "tui-secret-key-123" not in cfg_p.read_text(encoding="utf-8")
        assert "tui-secret-key-123" not in (proj / "out" / "manifest.json").read_text(encoding="utf-8")
        assert (proj / "config.yaml.bak").is_file()
        cfg_data = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        assert cfg_data["llm"]["base_url"] == srv.base_url
        assert cfg_data["tickets"]["id_column"] == "ref_id"
        assert cfg_data["tickets"]["text_column"] == "message_body"
        assert (proj / "out" / "export.csv").is_file()


def test_cli_ui_subcommand_and_empty_argv_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_p = tmp_path / "config.yaml"
    monkeypatch.setattr("builtins.input", lambda _prompt="": "0")
    assert cli_main(["ui", "--config", str(cfg_p)]) == 0
    monkeypatch.chdir(tmp_path)
    assert cli_main([]) == 0
