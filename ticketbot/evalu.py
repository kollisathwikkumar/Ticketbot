"""Summary, manual fixes, gold sampling, accuracy evaluation, and run comparison."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from .io import norm_text, read_csv, read_json, read_tickets, write_csv, write_json


def summarize_classifications(cfg: dict[str, Any]) -> dict[str, Any]:
    """Summarize intent counts and group normalized duplicate texts to flag inconsistencies."""
    cls_path = cfg["_meta"]["out_dir"] / "classified.csv"
    if not cls_path.is_file():
        raise FileNotFoundError(f"No classified file at {cls_path}. Run `classify` first.")
    rows = read_csv(cls_path)
    intent_counts = Counter(r["intent"] for r in rows)

    groups: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        groups.setdefault(norm_text(r["text"]), []).append(r)
    inconsistent = [
        {"norm": norm, "intents": sorted({i["intent"] for i in items}), "items": items}
        for norm, items in groups.items() if len({i["intent"] for i in items}) > 1
    ]

    overlaps = [r for r in rows if r.get("rule_overlaps")]
    lines = [f"Total classified: {len(rows)}", "Intent counts:"]
    lines.extend(f"  {k}: {v}" for k, v in sorted(intent_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if overlaps:
        lines.append(f"OVERLAPPING rule matches ({len(overlaps)}):")
        lines.extend(f"  {r['id']} -> chosen={r['intent']} (matched: {r['rule_overlaps']})" for r in overlaps[:10])
    if inconsistent:
        lines.append(f"INCONSISTENT normalized text groups ({len(inconsistent)}):")
        for grp in inconsistent:
            ids = ", ".join(f"{i['id']}={i['intent']}" for i in grp["items"])
            lines.append(f"  [{ids}] -> {grp['norm'][:70]}")
    else:
        lines.append("No inconsistent normalized text groups found.")
    return {"counts": dict(intent_counts), "inconsistent_groups": inconsistent, "rule_overlaps": overlaps, "report_text": "\n".join(lines)}


def apply_fixes(cfg: dict[str, Any], pairs: list[str]) -> dict[str, Any]:
    """Apply manual ID=intent overrides and update classified.csv."""
    out_dir: Path = cfg["_meta"]["out_dir"]
    cls_path = out_dir / "classified.csv"
    if not cls_path.is_file():
        raise FileNotFoundError(f"No classified file at {cls_path}. Run `classify` first.")
    rows = read_csv(cls_path)
    by_id = {r["id"]: r for r in rows}
    allowed = set(cfg["_meta"]["intent_names"])
    overrides_path = out_dir / "manual_overrides.json"
    overrides: dict[str, str] = read_json(overrides_path, default={}) or {}
    updated: list[str] = []

    for spec in pairs:
        if "=" not in spec:
            raise ValueError(f"Invalid fix format '{spec}'. Expected ID=intent.")
        tid, new_intent = [x.strip() for x in spec.split("=", 1)]
        if tid not in by_id:
            raise ValueError(f"Ticket ID '{tid}' not found in {cls_path}.")
        if new_intent not in allowed:
            raise ValueError(f"Unknown intent '{new_intent}'. Allowed: {sorted(allowed)}")
        overrides[tid] = new_intent
        by_id[tid].update({"intent": new_intent, "source": "manual", "attempts": "0"})
        updated.append(f"{tid}={new_intent}")

    write_json(overrides_path, overrides)
    write_csv(cls_path, rows, ["id", "text", "intent", "source", "attempts"])
    return {"updated": updated, "count": len(updated)}


def sample_gold_template(cfg: dict[str, Any], n: int, seed: int, output_path: Path | None = None) -> Path:
    """Write a blank gold-label CSV template using deterministic sampling."""
    t_cfg = cfg["tickets"]
    tickets = read_tickets(cfg["_meta"]["ticket_paths"], t_cfg["id_column"], t_cfg["text_column"])
    chosen = random.Random(seed).sample(tickets, min(n, len(tickets)))
    dest = output_path or (cfg["_meta"]["out_dir"] / "gold_sample_template.csv")
    rows = [{t_cfg["id_column"]: t["id"], t_cfg["text_column"]: t["text"], "gold_intent": ""} for t in chosen]
    write_csv(dest, rows, [t_cfg["id_column"], t_cfg["text_column"], "gold_intent"])
    return dest


def evaluate_gold(cfg: dict[str, Any], gold_path: Path) -> dict[str, Any]:
    """Score classified.csv against a human-labelled gold CSV."""
    cls_path = cfg["_meta"]["out_dir"] / "classified.csv"
    if not cls_path.is_file():
        raise FileNotFoundError(f"No classified file at {cls_path}. Run `classify` first.")
    pred_by_id = {r["id"]: r for r in read_csv(cls_path)}
    gold_rows = read_csv(gold_path)
    if not gold_rows:
        raise ValueError(f"Gold file is empty: {gold_path}")

    id_col = cfg["tickets"]["id_column"]
    sample = gold_rows[0]
    g_id_col = id_col if id_col in sample else ("id" if "id" in sample else None)
    g_int_col = "gold_intent" if "gold_intent" in sample else ("intent" if "intent" in sample else None)
    if not g_id_col or not g_int_col:
        raise ValueError(f"Gold CSV {gold_path} must contain '{id_col}' (or 'id') and 'gold_intent' (or 'intent').")

    pairs: list[tuple[str, str, str, str]] = []
    for gr in gold_rows:
        tid = str(gr.get(g_id_col) or "").strip()
        g_intent = str(gr.get(g_int_col) or "").strip()
        if not tid or not g_intent:
            continue
        if tid not in pred_by_id:
            raise ValueError(f"Gold ticket '{tid}' missing from {cls_path}.")
        pairs.append((tid, g_intent, pred_by_id[tid]["intent"], pred_by_id[tid]["text"]))
    if not pairs:
        raise ValueError("Gold file has no non-empty labels.")

    correct, total = sum(1 for _, g, p, _ in pairs if g == p), len(pairs)
    accuracy = correct / total
    labels = sorted({g for _, g, _, _ in pairs} | {p for _, _, p, _ in pairs})
    per_intent: dict[str, dict[str, float]] = {}
    for lbl in labels:
        tp = sum(1 for _, g, p, _ in pairs if g == lbl and p == lbl)
        fp = sum(1 for _, g, p, _ in pairs if g != lbl and p == lbl)
        fn = sum(1 for _, g, p, _ in pairs if g == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_intent[lbl] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}

    confusions = Counter((g, p) for _, g, p, _ in pairs if g != p)
    misses = [(tid, g, p, txt) for tid, g, p, txt in pairs if g != p]
    lines = [f"Evaluated {total} labelled tickets: accuracy = {correct}/{total} ({accuracy:.1%})", "Per-intent metrics:"]
    lines.extend(
        f"  {lbl}: P={per_intent[lbl]['precision']:.2f} R={per_intent[lbl]['recall']:.2f} "
        f"F1={per_intent[lbl]['f1']:.2f} (support={int(per_intent[lbl]['support'])})"
        for lbl in labels
    )
    if confusions:
        lines.append("Confusion pairs (gold -> predicted):")
        lines.extend(f"  {g} -> {p}: {cnt}" for (g, p), cnt in confusions.most_common())
        lines.append("Misses:")
        lines.extend(f"  {tid}: gold={g} pred={p} | {txt[:70]}" for tid, g, p, txt in misses)
    else:
        lines.append("No misses.")

    return {
        "total": total, "correct": correct, "accuracy": accuracy, "per_intent": per_intent,
        "confusions": {f"{g}->{p}": c for (g, p), c in confusions.items()},
        "misses": [{"id": tid, "gold": g, "pred": p, "text": txt} for tid, g, p, txt in misses],
        "report_text": "\n".join(lines),
    }


def compare_runs(run_a: Path, run_b: Path) -> dict[str, Any]:
    """Compare two classified.csv runs and report every label change."""
    def _csv(p: Path) -> Path:
        target = p / "classified.csv" if p.is_dir() else p
        if not target.is_file():
            raise FileNotFoundError(f"Classification CSV not found: {target}")
        return target

    rows_a = {r["id"]: r["intent"] for r in read_csv(_csv(run_a))}
    rows_b = {r["id"]: r["intent"] for r in read_csv(_csv(run_b))}
    changes = [{"id": tid, "from": rows_a[tid], "to": rows_b[tid]} for tid in sorted(set(rows_a) & set(rows_b)) if rows_a[tid] != rows_b[tid]]
    added = sorted(set(rows_b) - set(rows_a))
    removed = sorted(set(rows_a) - set(rows_b))
    lines = [f"Compared {len(rows_a)} (A) vs {len(rows_b)} (B) tickets: {len(changes)} changed, {len(added)} added, {len(removed)} removed."]
    lines.extend(f"  {ch['id']}: {ch['from']} -> {ch['to']}" for ch in changes)
    return {"changes": changes, "added": added, "removed": removed, "report_text": "\n".join(lines)}
