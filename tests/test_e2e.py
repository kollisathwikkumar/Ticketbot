"""Ephemeral end-to-end tests for init, doctor, analyze, policy auto-sync, ticket updates, and zero-fake-data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.mock_llm import MockLLMServer
from ticketbot.analyze import analyze_tickets
from ticketbot.cli import main as cli_main
from ticketbot.io import read_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_contains_no_fake_examples_or_csvs() -> None:
    assert not (REPO_ROOT / "examples").exists()
    assert list(REPO_ROOT.glob("*.csv")) == []
    assert list((REPO_ROOT / "tests").glob("*.csv")) == []


def test_init_and_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "mock-token")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "policy.txt").write_text("1. billing_help: Billing or invoice questions.\n", encoding="utf-8")
    cfg_p = proj / "config.yaml"

    with MockLLMServer() as srv:
        assert cli_main(["init", "--config", str(cfg_p)]) == 0
        assert cfg_p.is_file()
        data = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        data["llm"]["base_url"] = srv.base_url
        data["tickets"] = {"path": "tickets.csv", "id_column": "tid", "text_column": "body"}
        cfg_p.write_text(yaml.safe_dump(data), encoding="utf-8")
        modified = cfg_p.read_text(encoding="utf-8")

        assert cli_main(["init", "--config", str(cfg_p), "--propose"]) == 0
        assert cfg_p.read_text(encoding="utf-8") == modified
        proposed = proj / "config.proposed.yaml"
        assert proposed.is_file()
        assert "HUMAN REVIEW REQUIRED" in proposed.read_text(encoding="utf-8")

        (proj / "tickets.csv").write_text("tid,body\nT1,Billing question\n", encoding="utf-8")
        assert cli_main(["doctor", "--config", str(cfg_p)]) == 0


def test_analyze_detects_columns_duplicates_pii_and_non_ascii(tmp_path: Path) -> None:
    t_path = tmp_path / "inbox.csv"
    t_path.write_text(
        "\ufeffref_code,customer_note\n"
        'R1,"stop"\n'
        'R2,"STOP!"\n'
        'R3,"Invoice issue email a@b.com phone +1 555-234-5678 😊"\n'
        'R4,""\n',
        encoding="utf-8",
    )
    res = analyze_tickets([t_path], out_dir=tmp_path / "out")
    assert res["selected_id_column"] == "ref_code"
    assert res["selected_text_column"] == "customer_note"
    assert res["total_rows"] == 4
    assert res["empty_messages"] == 1
    assert res["non_ascii_rows"] == 1
    assert res["pii_counts"] == {"emails": 1, "phones": 1}
    assert any(c["phrase"] == "stop" and c["count"] == 2 for c in res["rule_candidates"])
    assert (tmp_path / "out" / "analysis.json").is_file()
    # Raw PII must never appear in report_text
    assert "a@b.com" not in res["report_text"]
    assert "555-234-5678" not in res["report_text"]


def test_policy_auto_sync_and_ticket_update_reruns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "mock-token")
    proj = tmp_path / "live_proj"
    proj.mkdir()
    tickets_p = proj / "inbox.csv"
    policy_p = proj / "policy.txt"
    cfg_p = proj / "config.yaml"

    tickets_p.write_text(
        "uid,msg\n"
        'A1,"Need billing invoice copy"\n'
        'A2,"Password reset link broken"\n',
        encoding="utf-8",
    )
    policy_p.write_text(
        "1. billing_help: Billing or invoice questions.\n"
        "2. login_help: Password reset or login errors.\n",
        encoding="utf-8",
    )

    with MockLLMServer() as srv:
        monkeypatch.setenv("LLM_BASE_URL", srv.base_url)
        monkeypatch.setenv("LLM_MODEL", "mock-model")

        # First run with no config.yaml: auto-creates config.yaml, analyzes, syncs policy, classifies, drafts, exports
        rc = cli_main([
            "run-all",
            "--config", str(cfg_p),
            "--tickets", str(tickets_p),
            "--policy", str(policy_p),
            "--auto-pick", "2",
            "--judge",
        ])
        assert rc == 0
        out = proj / "out"
        for fname in (
            "analysis.json", "classified.csv", "classified_messages.csv",
            "drafts.json", "drafted_replies.csv", "export.csv",
            "cost_report.txt", "processing_report.md", "manifest.json",
        ):
            assert (out / fname).is_file()
        manifest1 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest1["policy_sha256"]
        assert manifest1["tickets_signature"]

        # Manual fix on A1 must survive policy updates and ticket updates
        assert cli_main(["fix", "--config", str(cfg_p), "A1=login_help"]) == 0

        # Update policy file -> triggers auto-backup (config.yaml.bak) and auto-sync
        policy_p.write_text(
            "1. billing_help: Billing or invoice questions.\n"
            "2. login_help: Password reset or login errors.\n"
            "3. shipping_delay: Delivery or tracking delays.\n",
            encoding="utf-8",
        )
        # Also add a new ticket row -> cache/classify updates automatically
        tickets_p.write_text(
            "uid,msg\n"
            'A1,"Need billing invoice copy"\n'
            'A2,"Password reset link broken"\n'
            'A3,"Shipping delay on my parcel"\n',
            encoding="utf-8",
        )
        assert cli_main(["run-all", "--config", str(cfg_p), "--auto-pick", "3"]) == 0
        assert (proj / "config.yaml.bak").is_file()
        synced_cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        assert any(i["name"] == "shipping_delay" for i in synced_cfg["intents"])

        cls_rows = {r["id"]: r for r in read_csv(out / "classified.csv")}
        assert len(cls_rows) == 3
        assert cls_rows["A1"]["intent"] == "login_help" and cls_rows["A1"]["source"] == "manual"
        assert cls_rows["A3"]["intent"] == "shipping_delay"
