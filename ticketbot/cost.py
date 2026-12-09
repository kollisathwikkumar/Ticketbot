"""Cost-per-1,000-tickets calculator using API-reported usage and config prices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import read_csv, read_json, read_jsonl


def _sum_usage(records: list[dict[str, Any]], tasks: set[str], active_ids: set[str] | None = None) -> dict[str, int]:
    latest_run: dict[tuple[str, str], str] = {}
    for rec in records:
        t = str(rec.get("task") or "")
        if t in tasks and rec.get("id") and rec.get("run_id"):
            latest_run[(t, str(rec["id"]))] = str(rec["run_id"])

    totals = {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    for rec in records:
        t = str(rec.get("task") or "")
        if t not in tasks:
            continue
        tid, rid = rec.get("id"), rec.get("run_id")
        if active_ids is not None and tid and str(tid) not in active_ids:
            continue
        if tid and rid and latest_run.get((t, str(tid))) != str(rid):
            continue
        totals["calls"] += 1
        totals["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        totals["cached_tokens"] += int(rec.get("cached_tokens") or 0)
        totals["completion_tokens"] += int(rec.get("completion_tokens") or 0)
    return totals


def _usage_cost(totals: dict[str, int], pricing: dict[str, float]) -> tuple[float, int]:
    uncached = max(0, totals["prompt_tokens"] - totals["cached_tokens"])
    cost = (
        uncached * pricing["input_per_m"]
        + totals["cached_tokens"] * pricing["cached_input_per_m"]
        + totals["completion_tokens"] * pricing["output_per_m"]
    ) / 1_000_000.0
    return cost, uncached


def compute_cost_report(cfg: dict[str, Any], write_report: bool = True) -> dict[str, Any]:
    """Compute observed and projected $/1,000-ticket costs and optionally save out/cost_report.txt."""
    out_dir: Path = cfg["_meta"]["out_dir"]
    pricing = cfg["pricing"]
    usage_records = read_jsonl(out_dir / "usage.jsonl")
    classified_rows = read_csv(out_dir / "classified.csv") if (out_dir / "classified.csv").exists() else []
    drafts = read_json(out_dir / "drafts.json", default={}) or {}

    cls_ids = {r["id"] for r in classified_rows} if classified_rows else None
    dft_ids = set(drafts.keys()) if drafts else None

    cls_usage = _sum_usage(usage_records, {"classify"}, active_ids=cls_ids)
    dft_usage = _sum_usage(usage_records, {"draft", "judge"}, active_ids=dft_ids)
    cls_cost_obs, cls_uncached = _usage_cost(cls_usage, pricing)
    dft_cost_obs, dft_uncached = _usage_cost(dft_usage, pricing)

    n_classified = len(classified_rows)
    n_rules = sum(1 for r in classified_rows if r.get("source") == "rule")
    n_drafted = len(drafts)
    cls_per_ticket = (cls_cost_obs / n_classified) if n_classified else 0.0
    cls_per_1k = cls_per_ticket * 1000.0
    dft_per_ticket = (dft_cost_obs / n_drafted) if n_drafted else 0.0
    both_per_1k = (cls_per_ticket + dft_per_ticket) * 1000.0

    lines = [
        f"Pricing ($/1M tokens): input=${pricing['input_per_m']:.4f}, cached=${pricing['cached_input_per_m']:.4f}, output=${pricing['output_per_m']:.4f}",
        f"Classification: {n_classified} tickets ({n_rules} by rule, {cls_usage['calls']} LLM calls)",
        f"  tokens: uncached_in={cls_uncached} (prompt={cls_usage['prompt_tokens']} - cached={cls_usage['cached_tokens']}), cached_in={cls_usage['cached_tokens']}, out={cls_usage['completion_tokens']}",
        f"  cost = ({cls_uncached}*{pricing['input_per_m']} + {cls_usage['cached_tokens']}*{pricing['cached_input_per_m']} + {cls_usage['completion_tokens']}*{pricing['output_per_m']}) / 1,000,000 = ${cls_cost_obs:.6f}",
        f"  per 1,000 = (${cls_cost_obs:.6f} / {n_classified or 1}) * 1,000 = ${cls_per_1k:.4f}",
        f"Drafting (+judge): {n_drafted} drafted tickets ({dft_usage['calls']} LLM calls); tokens: uncached_in={dft_uncached}, cached_in={dft_usage['cached_tokens']}, out={dft_usage['completion_tokens']}",
        f"  draft per 1,000 = (${dft_cost_obs:.6f} / {n_drafted or 1}) * 1,000 = ${dft_per_ticket * 1000:.4f}",
        f"COST PER 1,000 (classification only): ${cls_per_1k:.4f}",
        f"COST PER 1,000 (classification + reply for every ticket): ${both_per_1k:.4f}",
    ]
    if n_drafted == 0:
        lines.append("Note: No drafts recorded yet; reply cost component is $0.0000 until `draft` runs.")

    report_text = "\n".join(lines)
    if write_report:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cost_report.txt").write_text(report_text + "\n", encoding="utf-8")

    return {
        "pricing": pricing, "classified_tickets": n_classified, "rule_tickets": n_rules,
        "drafted_tickets": n_drafted, "classify_usage": cls_usage, "draft_usage": dft_usage,
        "classify_cost_observed": cls_cost_obs, "draft_cost_observed": dft_cost_obs,
        "classify_per_1k": cls_per_1k, "classify_and_draft_per_1k": both_per_1k,
        "report_text": report_text,
    }
