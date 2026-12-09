"""Generate standard deliverable artifacts: classified_messages.csv, drafted_replies.csv, processing_report.md."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .cost import compute_cost_report
from .io import read_csv, read_json, write_csv
from .security import sanitize_text, sanitize_url_for_log


def _md_safe(val: Any) -> str:
    return str(val or "").replace("\r", " ").replace("\n", " ").replace("|", "/").replace("`", "'")


def write_deliverables(cfg: dict[str, Any]) -> dict[str, Path]:
    """Write classified_messages.csv, drafted_replies.csv, and processing_report.md into out/."""
    out_dir: Path = cfg["_meta"]["out_dir"]
    id_col = cfg["tickets"]["id_column"]
    text_col = cfg["tickets"]["text_column"]

    cls_rows = read_csv(out_dir / "classified.csv") if (out_dir / "classified.csv").exists() else []
    cls_by_id = {r["id"]: r for r in cls_rows}
    drafts = read_json(out_dir / "drafts.json", default={}) or {}
    analysis = read_json(out_dir / "analysis.json", default={}) or {}
    manifest = read_json(out_dir / "manifest.json", default={}) or {}
    cost_rep = compute_cost_report(cfg, write_report=True)

    # 1. classified_messages.csv (formula-safe spreadsheet export)
    cls_out = [
        {id_col: r["id"], text_col: r["text"], "intent": r["intent"], "source": r["source"], "attempts": r["attempts"]}
        for r in cls_rows
    ]
    cls_path = out_dir / "classified_messages.csv"
    write_csv(cls_path, cls_out, [id_col, text_col, "intent", "source", "attempts"], sanitize_formulas=True)

    # 2. drafted_replies.csv (sync intent from classified.csv in case `fix` was run)
    draft_out = [
        {
            id_col: d["id"],
            "intent": cls_by_id.get(d["id"], {}).get("intent", d["intent"]),
            text_col: d.get("text", ""),
            "draft_reply": d.get("draft_reply", ""),
            "valid": str(bool(d.get("valid"))).lower(),
            "attempts": d.get("attempts", ""),
            "advisory_judge": d.get("advisory_judge", ""),
        }
        for d in drafts.values()
    ]
    draft_path = out_dir / "drafted_replies.csv"
    write_csv(
        draft_path, draft_out,
        [id_col, "intent", text_col, "draft_reply", "valid", "attempts", "advisory_judge"],
        sanitize_formulas=True,
    )

    # 3. processing_report.md (PII-redacted & Markdown-escaped)
    intent_counts = Counter(r["intent"] for r in cls_rows)
    source_counts = Counter(r["source"] for r in cls_rows)
    flagged = [r for r in cls_rows if r["intent"] == "NEEDS_REVIEW" or r["source"] == "flagged"]
    overlaps = [r for r in cls_rows if r.get("rule_overlaps")]
    failed_drafts = [d for d in drafts.values() if not d.get("valid")]
    sec = manifest.get("security") or {}
    pricing = cfg.get("pricing") or {}
    sec_cfg = cfg["_meta"].get("security_cfg")

    lines = [
        f"# Processing Report ({_md_safe(cfg['project'])})",
        "",
        "## 1. Summary",
        f"- **Tickets file:** `{_md_safe(cfg['tickets']['path'])}` (`{len(cls_rows)}` tickets)",
        f"- **Policy file:** `{_md_safe(cfg.get('policy_file') or 'none')}` (`{len(cfg['intents'])}` intents)",
        f"- **Model:** `{_md_safe(cfg['llm']['model'])}` via `{_md_safe(sanitize_url_for_log(str(cfg['llm']['base_url'])))}`",
        f"- **Classification sources:** rules=`{source_counts.get('rule', 0)}`, llm=`{source_counts.get('llm', 0)}`, manual=`{source_counts.get('manual', 0)}`, flagged=`{source_counts.get('flagged', 0)}`",
        f"- **Near-duplicate clusters detected:** `{len(analysis.get('near_duplicate_clusters') or [])}`",
        "",
        "### Intent Counts",
        "| Intent | Count |",
        "| --- | ---: |",
        *[f"| `{_md_safe(intent)}` | {cnt} |" for intent, cnt in sorted(intent_counts.items(), key=lambda kv: (-kv[1], kv[0]))],
        "",
        "## 2. Validation Results",
        f"- **Drafted replies:** `{len(drafts)}` (`{sum(1 for d in drafts.values() if d.get('valid'))}` valid, `{len(failed_drafts)}` invalid)",
        "",
        "| ID | Intent | Valid | Attempts | Advisory Judge |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for d in drafts.values():
        cur_intent = cls_by_id.get(d["id"], {}).get("intent", d["intent"])
        judge_note, _ = sanitize_text(str(d.get("advisory_judge") or "not run"), security_cfg=sec_cfg)
        lines.append(f"| `{_md_safe(d['id'])}` | `{_md_safe(cur_intent)}` | {bool(d.get('valid'))} | {d.get('attempts', '')} | {_md_safe(judge_note)} |")

    lines.extend([
        "",
        "## 3. Failures & Security Filtering",
        f"- **Flagged (`NEEDS_REVIEW`) tickets:** `{len(flagged)}`",
    ])
    for r in flagged:
        safe_snip, _ = sanitize_text(r["text"][:80], security_cfg=sec_cfg)
        lines.append(f"  - `{_md_safe(r['id'])}`: {_md_safe(safe_snip)}")
    lines.append(f"- **Overlapping multi-rule matches (for review):** `{len(overlaps)}`")
    for r in overlaps[:20]:
        lines.append(f"  - `{_md_safe(r['id'])}`: chosen=`{_md_safe(r['intent'])}`, matched=`{_md_safe(r['rule_overlaps'])}`")
    lines.append(f"- **Failed drafts:** `{len(failed_drafts)}`")
    for d in failed_drafts:
        lines.append(f"  - `{_md_safe(d['id'])}`: {_md_safe('; '.join(d.get('validation_errors') or []))}")
    lines.extend([
        f"- **Outbound security firewall:** enabled=`{sec.get('enabled', True)}`, column sent to LLM=`{_md_safe(text_col)}`, redactions=`{sec.get('redactions', {})}`",
        "",
        "## 4. Limitations",
        "- Classification accuracy can only be measured against a human-labelled gold CSV (`ticketbot eval --gold <file>`).",
        "- Code validation (`validate.py`) checks deterministic rules (word count, ASCII, regexes, allowed prices, language markers); it cannot evaluate tone or subtle semantic nuance beyond regexes (`--judge` is advisory only).",
        "- Only `text_column` is sent to the LLM, while free-text prose without structured patterns may still pass through.",
    ])
    if all(float(pricing.get(k, 0.0)) == 0.0 for k in ("input_per_m", "cached_input_per_m", "output_per_m")):
        lines.append("- Token prices in `config.yaml` (`pricing`) are currently `$0.0000/1M`; set your provider's rates via `ticketbot ui` (option `3`) and re-run `ticketbot cost` to compute dollars from saved usage.")

    lines.extend([
        "",
        "## 5. Actual Token Usage & Cost",
        "```text",
        cost_rep["report_text"],
        "```",
    ])

    rep_path = out_dir / "processing_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"classified_messages": cls_path, "drafted_replies": draft_path, "processing_report": rep_path}
