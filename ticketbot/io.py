"""File I/O, optional XLSX export, formula-injection guard, locking, and manifest helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .security import sanitize_text, sanitize_url_for_log

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

_FORMULA_PREFIX_RE = re.compile(r"^\s*[=+\-@\t\r]")


def norm_text(text: str) -> str:
    """Normalize text for duplicate/cluster comparison."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def strip_code_fence(raw: str) -> str:
    """Strip an outer Markdown ```lang ... ``` fence without regex backtracking."""
    text = raw.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def safe_spreadsheet_cell(val: Any) -> str:
    """Prevent CSV/XLSX spreadsheet formula injection (CWE-1236)."""
    if val is None:
        return ""
    s = str(val)
    if _FORMULA_PREFIX_RE.match(s) or s.startswith(("\t", "\r")):
        return "'" + s
    return s


def redact_text(text: str, redact_cfg: dict[str, Any] | None) -> str:
    """Mask sensitive info before sending text to an LLM."""
    cleaned, _ = sanitize_text(text, security_cfg=redact_cfg, escape_ticket_tags=False)
    return cleaned


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file with UTF-8 BOM tolerance."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def write_csv(
    path: Path, rows: list[dict[str, Any]], fieldnames: list[str], sanitize_formulas: bool = False
) -> None:
    """Write rows to a UTF-8 CSV file, optionally escaping spreadsheet formulas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out_row = {}
            for k in fieldnames:
                v = "" if row.get(k) is None else row.get(k)
                out_row[k] = safe_spreadsheet_cell(v) if sanitize_formulas else v
            w.writerow(out_row)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, skipping corrupted trailing/partial lines with a warning."""
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    items.append(obj)
            except json.JSONDecodeError:
                print(f"WARNING: Skipping malformed JSONL line {idx} in {path}", file=sys.stderr)
    return items


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line to a UTF-8 JSONL file with advisory file locking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def read_json(path: Path, default: Any = None) -> Any:
    """Read a UTF-8 JSON file or return default when absent."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    """Write formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    try:
        import openpyxl  # type: ignore
    except ImportError as exc:
        raise RuntimeError("XLSX input requires optional 'openpyxl' (pip install openpyxl).") from exc
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows_iter = wb.active.iter_rows(values_only=True)
        headers = [str(h or "").strip() for h in next(rows_iter, ())]
        if not headers:
            return []
        out: list[dict[str, str]] = []
        for vals in rows_iter:
            row = {headers[i]: ("" if vals[i] is None else str(vals[i])) for i in range(len(headers)) if i < len(vals)}
            if any(v != "" for v in row.values()):
                out.append(row)
        return out
    finally:
        wb.close()


def read_raw_rows(paths: list[Path]) -> list[tuple[Path, str, list[str], list[dict[str, str]]]]:
    """Read raw rows, headers, and encoding labels from CSV, JSONL, or XLSX files."""
    loaded: list[tuple[Path, str, list[str], list[dict[str, str]]]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Tickets file not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            raw_bytes = path.read_bytes()
            enc = "utf-8-sig" if raw_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                headers = list(reader.fieldnames or [])
                rows = [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in reader]
        elif ext == ".jsonl":
            enc = "utf-8 (jsonl)"
            rows = [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in read_jsonl(path)]
            headers = []
            for r in rows:
                for k in r:
                    if k not in headers:
                        headers.append(k)
        elif ext == ".xlsx":
            enc = "xlsx"
            rows = _read_xlsx(path)
            headers = list(rows[0].keys()) if rows else []
        else:
            raise ValueError(f"Unsupported ticket format '{path.suffix}' in {path}. Use .csv, .jsonl, or .xlsx.")
        loaded.append((path, enc, headers, rows))
    return loaded


def read_tickets(paths: list[Path], id_col: str, text_col: str) -> list[dict[str, str]]:
    """Load tickets from CSV, JSONL, or XLSX files and normalize to id/text keys."""
    tickets: list[dict[str, str]] = []
    seen: set[str] = set()
    for path, _, _, raw_rows in read_raw_rows(paths):
        for idx, row in enumerate(raw_rows, start=1):
            if id_col not in row or text_col not in row:
                raise ValueError(f"Missing '{id_col}'/'{text_col}' in {path} row {idx}. Found: {list(row.keys())}")
            tid = str(row[id_col]).strip()
            if not tid:
                raise ValueError(f"Empty ticket id in '{id_col}' at {path} row {idx}.")
            if tid in seen:
                raise ValueError(f"Duplicate ticket id '{tid}' in {path} row {idx}.")
            seen.add(tid)
            tickets.append({"id": tid, "text": str(row[text_col])})
    return tickets


def compute_tickets_signature(paths: list[Path]) -> str:
    """Compute a deterministic SHA-256 prefix over the current ticket files' contents."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def write_export(path: Path, fmt: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Export rows as csv, json, or xlsx (lazy openpyxl) with formula-injection protection."""
    fmt_low = fmt.lower()
    if fmt_low == "csv":
        write_csv(path, rows, fieldnames, sanitize_formulas=True)
    elif fmt_low == "json":
        write_json(path, [{k: r.get(k, "") for k in fieldnames} for r in rows])
    elif fmt_low == "xlsx":
        try:
            import openpyxl  # type: ignore
        except ImportError as exc:
            raise RuntimeError("XLSX export requires optional 'openpyxl' (pip install openpyxl).") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(fieldnames)
        for r in rows:
            ws.append([safe_spreadsheet_cell(r.get(k, "")) for k in fieldnames])
            for cell in ws[ws.max_row]:
                cell.data_type = "s"
        wb.save(path)
    else:
        raise ValueError(f"Unsupported export format '{fmt}'. Choose csv, xlsx, or json.")


def write_manifest(
    out_dir: Path,
    command: str,
    cfg: dict[str, Any],
    counts: dict[str, Any],
    token_usage: dict[str, int] | None = None,
    prompt_hashes: dict[str, str] | None = None,
    errors: list[str] | None = None,
    security_redactions: dict[str, int] | None = None,
) -> Path:
    """Write out/manifest.json for reproducibility (never logs API keys or raw PII)."""
    meta = cfg["_meta"]
    manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool_version": __version__,
        "command": command,
        "config_hash": meta["config_hash"],
        "policy_sha256": meta.get("policy_sha256", ""),
        "tickets_signature": meta.get("tickets_signature", ""),
        "prompt_hashes": prompt_hashes or {},
        "model": cfg["llm"]["model"],
        "base_url": sanitize_url_for_log(str(cfg["llm"]["base_url"])),
        "security": {
            "enabled": meta.get("security_cfg", {}).get("enabled", True),
            "llm_text_column_only": cfg["tickets"]["text_column"],
            "redactions": security_redactions or {},
        },
        "counts": counts,
        "token_usage": token_usage or {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0},
        "errors": errors or [],
    }
    path = out_dir / "manifest.json"
    write_json(path, manifest)
    return path
