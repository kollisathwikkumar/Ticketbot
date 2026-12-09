"""Pre-classification ticket analysis and structural column auto-detection."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .io import norm_text, read_raw_rows, write_json
from .security import sanitize_text, scan_sensitive_counts


def detect_columns(headers: list[str], rows: list[dict[str, str]]) -> tuple[str, str]:
    """Infer likely (id_column, text_column) purely from header names and value shape."""
    if len(headers) < 2:
        raise ValueError(f"Need at least 2 columns to detect id/text columns; found {headers}.")
    sample = rows[:100]

    def _id_score(col: str) -> tuple[int, int, float]:
        vals = [str(r.get(col, "")).strip() for r in sample if str(r.get(col, "")).strip()]
        unique = 1 if vals and len(set(vals)) == len(vals) else 0
        low = col.lower()
        name_hint = 1 if (low in ("id", "uid", "key") or low.endswith(("_id", "_uid", "_key", "id"))) else 0
        avg_len = (sum(len(v) for v in vals) / len(vals)) if vals else 999.0
        no_spaces = 1 if vals and all(" " not in v for v in vals) else 0
        return (unique + no_spaces + name_hint, 1 if avg_len <= 32 else 0, -avg_len)

    id_col = max(headers, key=_id_score)
    remaining = [h for h in headers if h != id_col]

    def _text_score(col: str) -> float:
        vals = [str(r.get(col, "")).strip() for r in sample]
        return (sum(len(v) for v in vals) / len(vals)) if vals else 0.0

    text_col = max(remaining, key=_text_score)
    return id_col, text_col


def analyze_tickets(
    paths: list[Path],
    id_col: str | None = None,
    text_col: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect ticket files for columns, empties, duplicates, ASCII/language profile, PII, and rule candidates."""
    raw_files = read_raw_rows(paths)
    all_headers: list[str] = []
    all_rows: list[dict[str, str]] = []
    file_summaries: list[dict[str, Any]] = []

    for path, enc, headers, rows in raw_files:
        for h in headers:
            if h not in all_headers:
                all_headers.append(h)
        all_rows.extend(rows)
        file_summaries.append({"path": str(path), "encoding": enc, "rows": len(rows), "headers": headers})

    if not all_rows:
        raise ValueError(f"Ticket file(s) contain 0 rows: {[str(p) for p in paths]}")

    auto_id, auto_text = detect_columns(all_headers, all_rows)
    if id_col and id_col not in all_headers:
        raise ValueError(f"Configured id_column '{id_col}' not found in headers: {all_headers}")
    if text_col and text_col not in all_headers:
        raise ValueError(f"Configured text_column '{text_col}' not found in headers: {all_headers}")
    chosen_id = id_col or auto_id
    chosen_text = text_col or auto_text

    empty_ids = 0
    empty_texts = 0
    exact_counts: Counter[str] = Counter()
    norm_groups: dict[str, list[tuple[str, str]]] = {}
    non_ascii_rows = 0
    non_ascii_chars: set[str] = set()
    pii_totals: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    short_counts: Counter[str] = Counter()

    for row in all_rows:
        tid = str(row.get(chosen_id, "")).strip()
        txt = str(row.get(chosen_text, ""))
        if not tid:
            empty_ids += 1
        if not txt.strip():
            empty_texts += 1
            continue
        exact_counts[txt] += 1
        safe_txt, _ = sanitize_text(txt, escape_ticket_tags=False)
        norm = norm_text(safe_txt)
        norm_groups.setdefault(norm, []).append((tid, safe_txt))
        if not txt.isascii():
            non_ascii_rows += 1
            non_ascii_chars.update(ch for ch in txt if ord(ch) >= 128)
        pii_totals.update(scan_sensitive_counts(txt))
        tokens = re.findall(r"[A-Za-z]{3,}", safe_txt.lower())
        token_counts.update(tokens)
        words = norm.split()
        if 1 <= len(words) <= 4:
            short_counts[" ".join(words)] += 1

    near_dups = [
        {"norm": norm, "count": len(items), "sample_ids": [i[0] for i in items[:4]], "sample_text": items[0][1][:80]}
        for norm, items in sorted(norm_groups.items(), key=lambda kv: -len(kv[1]))
        if len(items) > 1
    ]
    rule_candidates = [
        {"phrase": phrase, "count": cnt}
        for phrase, cnt in short_counts.most_common(10)
        if cnt >= 2
    ]
    local_only_cols = [h for h in all_headers if h != chosen_text]
    pii_summary = ", ".join(f"{k}={v}" for k, v in sorted(pii_totals.items())) or "none detected"

    report_lines = [
        f"Analyzed {len(all_rows)} rows across {len(file_summaries)} file(s):",
        *[f"  - {fs['path']} ({fs['encoding']}, {fs['rows']} rows, headers={fs['headers']})" for fs in file_summaries],
        f"Columns: id_column={chosen_id!r}, text_column={chosen_text!r}"
        + (" (auto-detected)" if (chosen_id != id_col or chosen_text != text_col) else ""),
        f"Privacy minimization: only {chosen_text!r} is sent to LLM; local-only columns={local_only_cols}",
        f"Data hygiene: empty_ids={empty_ids}, empty_messages={empty_texts}, exact_duplicate_texts={sum(c - 1 for c in exact_counts.values() if c > 1)}, near_duplicate_clusters={len(near_dups)}",
        f"Character profile: ascii_only={len(all_rows) - non_ascii_rows}/{len(all_rows)}, non_ascii={non_ascii_rows}/{len(all_rows)}"
        + (f" (sample chars: {''.join(sorted(non_ascii_chars)[:8])})" if non_ascii_chars else ""),
        f"Sensitive data scan (filtered before LLM, counts only): {pii_summary}",
        f"Top frequent words: {', '.join(f'{w}({c})' for w, c in token_counts.most_common(12))}",
    ]
    if near_dups:
        report_lines.append("Top repeated/near-duplicate message clusters:")
        for d in near_dups[:5]:
            report_lines.append(f"  - x{d['count']} ({', '.join(d['sample_ids'])}): {d['sample_text']}")
    if rule_candidates:
        report_lines.append("Short repeated messages (rule candidates):")
        for rc in rule_candidates:
            report_lines.append(f"  - {rc['phrase']!r} (x{rc['count']})")

    analysis = {
        "files": file_summaries,
        "total_rows": len(all_rows),
        "headers": all_headers,
        "detected_id_column": auto_id,
        "detected_text_column": auto_text,
        "selected_id_column": chosen_id,
        "selected_text_column": chosen_text,
        "empty_ids": empty_ids,
        "empty_messages": empty_texts,
        "near_duplicate_clusters": near_dups[:25],
        "non_ascii_rows": non_ascii_rows,
        "local_only_columns": local_only_cols,
        "pii_counts": {
            "emails": pii_totals.get("EMAIL", 0),
            "phones": pii_totals.get("PHONE", 0),
            **{k.lower(): v for k, v in pii_totals.items() if k not in ("EMAIL", "PHONE")},
        },
        "top_tokens": token_counts.most_common(25),
        "rule_candidates": rule_candidates,
        "report_text": "\n".join(report_lines),
    }
    if out_dir is not None:
        write_json(out_dir / "analysis.json", analysis)
    return analysis
