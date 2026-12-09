"""Tests for summary, fix, sample, eval, compare, export gate, and cost math."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ticketbot.cli import main as cli_main
from ticketbot.config import load_config
from ticketbot.cost import compute_cost_report
from ticketbot.evalu import apply_fixes, compare_runs, evaluate_gold, sample_gold_template, summarize_classifications
from ticketbot.io import append_jsonl, write_csv, write_json


def _setup_classified(tmp_path: Path) -> Path:
    (tmp_path / "tickets.csv").write_text(
        "id,msg\n1,Hello price?\n2,hello price!\n3,Payment failed\n4,Refund please\n",
        encoding="utf-8",
    )
    (tmp_path / "policy.txt").write_text("Policy.\n", encoding="utf-8")
    cfg = {
        "project": "eval_test",
        "tickets": {"path": "tickets.csv", "id_column": "id", "text_column": "msg"},
        "policy_file": "policy.txt",
        "intents": [
            {"name": "price", "description": "Price"},
            {"name": "payment", "description": "Payment"},
            {"name": "refund", "description": "Refund"},
        ],
        "reply": {"max_words": 10, "ascii_only": True},
        "llm": {"base_url": "http://127.0.0.1:9/v1", "api_key_env": "K", "model": "m", "temperature": 0},
        "pricing": {"input_per_m": 2.0, "cached_input_per_m": 0.5, "output_per_m": 4.0},
        "export": {"format": "csv", "columns": ["id", "intent", "draft_reply"], "column_names": {"id": "ticket_id", "intent": "intent", "draft_reply": "draft_reply"}},
    }
    cfg_p = tmp_path / "config.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_csv(
        tmp_path / "out" / "classified.csv",
        [
            {"id": "1", "text": "Hello price?", "intent": "price", "source": "llm", "attempts": "1"},
            {"id": "2", "text": "hello price!", "intent": "refund", "source": "llm", "attempts": "1"},
            {"id": "3", "text": "Payment failed", "intent": "NEEDS_REVIEW", "source": "flagged", "attempts": "3"},
            {"id": "4", "text": "Refund please", "intent": "refund", "source": "rule", "attempts": "0"},
        ],
        ["id", "text", "intent", "source", "attempts"],
    )
    return cfg_p


def test_summary_fix_sample_eval_compare(tmp_path: Path) -> None:
    cfg_p = _setup_classified(tmp_path)
    cfg = load_config(cfg_p)

    # Summary flags normalized duplicate ("Hello price?" vs "hello price!") with different intents
    s = summarize_classifications(cfg)
    assert len(s["inconsistent_groups"]) == 1

    # Save snapshot for --compare before fixing
    run_a = tmp_path / "run_a.csv"
    run_a.write_text((tmp_path / "out" / "classified.csv").read_text(encoding="utf-8"), encoding="utf-8")

    # Apply manual fixes
    fix_res = apply_fixes(cfg, ["2=price", "3=payment"])
    assert fix_res["count"] == 2
    comp = compare_runs(run_a, tmp_path / "out")
    assert len(comp["changes"]) == 2

    # Sample deterministic template
    tmpl = sample_gold_template(cfg, n=3, seed=7)
    assert len(read_csv_raw := (tmpl.read_text(encoding="utf-8").splitlines())) == 4  # header + 3 rows

    # Evaluate against gold CSV (one intentional miss on id 4)
    gold_p = tmp_path / "gold.csv"
    gold_p.write_text("id,gold_intent\n1,price\n2,price\n3,payment\n4,payment\n", encoding="utf-8")
    ev = evaluate_gold(cfg, gold_p)
    assert ev["total"] == 4
    assert ev["correct"] == 3
    assert ev["accuracy"] == pytest.approx(0.75)
    assert ev["confusions"] == {"payment->refund": 1}
    assert len(ev["misses"]) == 1


def test_export_refuses_bad_intent_and_bad_draft_unless_force(tmp_path: Path) -> None:
    cfg_p = _setup_classified(tmp_path)
    # Ticket 3 has NEEDS_REVIEW -> export must refuse
    assert cli_main(["export", "--config", str(cfg_p)]) == 1

    # Fix ticket 3, then add an invalid draft -> export must still refuse
    cfg = load_config(cfg_p)
    apply_fixes(cfg, ["3=payment"])
    write_json(
        tmp_path / "out" / "drafts.json",
        {"1": {"id": "1", "intent": "price", "draft_reply": "bad 😊", "valid": False, "validation_errors": ["Non-ASCII"]}},
    )
    assert cli_main(["export", "--config", str(cfg_p)]) == 1
    assert cli_main(["export", "--config", str(cfg_p), "--force", "--format", "json"]) == 0
    exported = json.loads((tmp_path / "out" / "export.json").read_text(encoding="utf-8"))
    assert len(exported) == 4
    assert "ticket_id" in exported[0]


def test_cost_arithmetic_matches_hand_computation(tmp_path: Path) -> None:
    cfg_p = _setup_classified(tmp_path)
    cfg = load_config(cfg_p)
    out = tmp_path / "out"
    # Pricing: input=$2/1M, cached=$0.50/1M, output=$4/1M
    # 4 classified tickets total (1 rule, 3 LLM). Suppose 3 classify calls total:
    # prompt=1500, cached=500 -> uncached=1000; completion=300
    # classify_obs = (1000*2.0 + 500*0.5 + 300*4.0)/1e6 = (2000 + 250 + 1200)/1e6 = $0.00345
    # classify_per_1k = (0.00345 / 4) * 1000 = $0.8625
    for tid in ("1", "2", "3"):
        append_jsonl(out / "usage.jsonl", {"task": "classify", "id": tid, "prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 100})
    # Add cached tokens on id 3? Let's keep exact numbers: 3 calls: prompt 500 each, set cached on one:
    (out / "usage.jsonl").unlink()
    append_jsonl(out / "usage.jsonl", {"task": "classify", "id": "1", "prompt_tokens": 600, "cached_tokens": 200, "completion_tokens": 100})
    append_jsonl(out / "usage.jsonl", {"task": "classify", "id": "2", "prompt_tokens": 900, "cached_tokens": 300, "completion_tokens": 200})
    # Draft 2 tickets: prompt=1000, cached=0, completion=500 -> draft_obs = (1000*2.0 + 500*4.0)/1e6 = $0.004
    # draft_per_ticket = 0.004 / 2 = $0.002 -> $2.00 per 1k
    append_jsonl(out / "usage.jsonl", {"task": "draft", "id": "1", "prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 250})
    append_jsonl(out / "usage.jsonl", {"task": "draft", "id": "2", "prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 250})
    write_json(out / "drafts.json", {"1": {"valid": True}, "2": {"valid": True}})

    rep = compute_cost_report(cfg)
    assert rep["classify_cost_observed"] == pytest.approx(0.00345)
    assert rep["classify_per_1k"] == pytest.approx(0.8625)
    assert rep["classify_and_draft_per_1k"] == pytest.approx(2.8625)
