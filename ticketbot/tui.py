"""Interactive Text-Based User Interface (TUI) for file updates, API setup, and runs."""

from __future__ import annotations

import getpass
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import yaml

from .analyze import analyze_tickets
from .classify import run_classify
from .config import ConfigError, clean_user_path, ensure_synced_config, load_config, load_dotenv, resolve_path, resolve_ticket_paths
from .cost import compute_cost_report
from .draft import run_draft
from .evalu import apply_fixes, evaluate_gold, sample_gold_template, summarize_classifications
from .io import read_json, read_tickets, write_manifest
from .llm import LLMError, call_chat_completions
from .report import write_deliverables
from .security import resolve_security_cfg, sanitize_url_for_log, validate_llm_url

API_PRESETS = {
    "1": ("DeepSeek", "https://api.deepseek.com", "deepseek-chat", {"thinking": {"type": "disabled"}}),
    "2": ("OpenAI", "https://api.openai.com/v1", "gpt-4o-mini", {}),
    "3": ("Local Ollama", "http://localhost:11434/v1", "llama3.2", {}),
    "4": ("Custom OpenAI-compatible", "", "", {}),
}


def _upsert_env_key(env_path: Path, key_name: str, key_value: str) -> None:
    if any(ch in key_name or ch in key_value for ch in ("\r", "\n")) or not key_name.strip():
        raise ValueError("Invalid characters or empty key name for .env entry.")
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    updated = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped and stripped.split("=", 1)[0].strip() == key_name:
            new_lines.append(f"{key_name}={key_value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key_name}={key_value}")
    payload = "\n".join(new_lines) + "\n"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    os.environ[key_name] = key_value


def _discover_files(base_dir: Path, exts: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for root in {base_dir, Path.cwd()}:
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in exts and p.name.lower() != "readme.md" and p not in found:
                    found.append(p)
    return found[:12]


def _pick_or_enter_file(
    prompt_label: str,
    base_dir: Path,
    exts: tuple[str, ...],
    input_fn: Callable[[str], str],
    print_fn: Callable[..., None],
) -> str:
    candidates = _discover_files(base_dir, exts)
    if candidates:
        print_fn(f"Detected matching files:")
        for idx, p in enumerate(candidates, start=1):
            print_fn(f"  [{idx}] {p}")
    raw = input_fn(f"{prompt_label} (number from list or file path/glob, blank to cancel): ").strip()
    if not raw:
        return ""
    if raw.isdigit() and 1 <= int(raw) <= len(candidates):
        return str(candidates[int(raw) - 1])
    return clean_user_path(raw)


def _read_raw_yaml(cfg_path: Path) -> dict[str, Any]:
    if cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "project": cfg_path.parent.name,
        "tickets": {"path": "tickets.csv", "id_column": "", "text_column": ""},
        "policy_file": "",
        "intents": [{"name": "general_inquiry", "description": "General customer inquiry"}],
        "tie_breaks": [],
        "rules": [],
        "reply": {"max_words": 80, "ascii_only": True, "match_customer_language": False},
        "llm": {
            "base_url": os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
            "api_key_env": "LLM_API_KEY",
            "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
            "temperature": 0,
            "max_tokens": 400,
        },
        "pricing": {"input_per_m": 0.0, "cached_input_per_m": 0.0, "output_per_m": 0.0},
        "redact": {"emails": True, "phones": True},
        "export": {"format": "csv", "columns": ["id", "intent", "draft_reply"]},
    }


def _save_yaml_with_backup(cfg_path: Path, data: dict[str, Any]) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg_path.is_file():
        cfg_path.with_name(cfg_path.name + ".bak").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    cfg_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _print_status(cfg_path: Path, print_fn: Callable[..., None]) -> None:
    load_dotenv([cfg_path.parent, Path.cwd()])
    width = min(72, shutil.get_terminal_size((72, 24)).columns)
    print_fn("\n" + "=" * width)
    print_fn("TICKETBOT INTERACTIVE WORKSPACE")
    print_fn("=" * width)
    if not cfg_path.is_file():
        print_fn(f"Config   : {cfg_path} [NOT CREATED YET]")
        print_fn("Use [1] Tickets, [2] Policy, or [3] API Setup to initialize.")
        print_fn("=" * width)
        return

    data = _read_raw_yaml(cfg_path)
    t_cfg = data.get("tickets") or {}
    llm_cfg = data.get("llm") or {}
    meta = data.get("metadata") or {}
    env_name = str(llm_cfg.get("api_key_env") or "LLM_API_KEY")
    key_state = "SET (hidden)" if os.environ.get(env_name) else "MISSING"

    policy_file = str(data.get("policy_file") or "")
    policy_state = "none"
    if policy_file:
        p_path = resolve_path(cfg_path.parent, policy_file)
        if p_path.is_file():
            from .config import sha256_full
            cur_sha = sha256_full(p_path.read_text(encoding="utf-8"))
            rec_sha = str(meta.get("policy_sha256") or "")
            policy_state = f"{policy_file} ({'in sync' if cur_sha == rec_sha else 'CHANGED -> sync recommended'})"
        else:
            policy_state = f"{policy_file} [MISSING]"

    sec = resolve_security_cfg(data)
    sec_state = "ON (PII/UPI/card/secret filter + extra cols local)" if sec.get("enabled", True) else "OFF"
    print_fn(f"Config   : {cfg_path}")
    print_fn(f"Tickets  : {t_cfg.get('path') or '(unset)'} | cols=({t_cfg.get('id_column') or '?'}, {t_cfg.get('text_column') or '?'})")
    print_fn(f"Policy   : {policy_state} | intents={len(data.get('intents') or [])}")
    print_fn(f"API      : {sanitize_url_for_log(str(llm_cfg.get('base_url') or ''))} | model={llm_cfg.get('model')} | {env_name}={key_state}")
    print_fn(f"Security : {sec_state}")
    manifest = read_json(cfg_path.parent / "out" / "manifest.json")
    if isinstance(manifest, dict):
        print_fn(f"Last run : {manifest.get('command')} @ {manifest.get('timestamp')} | counts={manifest.get('counts')}")
    print_fn("=" * width)


def _action_update_tickets(cfg_path: Path, input_fn: Callable[[str], str], print_fn: Callable[..., None]) -> None:
    chosen = _pick_or_enter_file("Ticket file", cfg_path.parent, (".csv", ".jsonl", ".xlsx"), input_fn, print_fn)
    if not chosen:
        return
    cfg_path, _, _ = ensure_synced_config(cfg_path, tickets_arg=chosen)
    cfg = load_config(cfg_path, require_tickets=True, require_policy=False)
    rep = analyze_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"], out_dir=cfg["_meta"]["out_dir"])
    write_manifest(cfg["_meta"]["out_dir"], "analyze", cfg, {"rows": rep["total_rows"]})
    print_fn("\n" + rep["report_text"])


def _action_update_policy(cfg_path: Path, input_fn: Callable[[str], str], print_fn: Callable[..., None]) -> None:
    chosen = _pick_or_enter_file("Policy file", cfg_path.parent, (".txt", ".md"), input_fn, print_fn)
    if not chosen:
        return
    cfg_path, _, msg = ensure_synced_config(cfg_path, policy_arg=chosen, force_sync=True)
    cfg = load_config(cfg_path, require_tickets=False, require_policy=True)
    write_manifest(cfg["_meta"]["out_dir"], "sync", cfg, {"intents": len(cfg["intents"])})
    print_fn(f"\n{msg}")
    print_fn(f"Synced {len(cfg['intents'])} intents: {', '.join(cfg['_meta']['intent_names'])}")


def _action_configure_api(
    cfg_path: Path,
    input_fn: Callable[[str], str],
    secret_fn: Callable[[str], str],
    print_fn: Callable[..., None],
) -> None:
    load_dotenv([cfg_path.parent, Path.cwd()])
    data = _read_raw_yaml(cfg_path)
    llm_cfg = dict(data.get("llm") or {})
    pricing = dict(data.get("pricing") or {})

    print_fn("\nSelect API provider preset:")
    for k, (label, url, model, _) in API_PRESETS.items():
        print_fn(f"  [{k}] {label}" + (f" ({url}, {model})" if url else ""))
    choice = input_fn("Provider [1-4, blank to keep current]: ").strip()

    if choice in API_PRESETS:
        _, preset_url, preset_model, preset_extra = API_PRESETS[choice]
        if preset_url:
            llm_cfg["base_url"] = preset_url
            llm_cfg["model"] = preset_model
            llm_cfg["extra_body"] = preset_extra
        else:
            new_url = input_fn(f"base_url [{llm_cfg.get('base_url', '')}]: ").strip()
            if new_url:
                llm_cfg["base_url"] = new_url

    new_model = input_fn(f"model [{llm_cfg.get('model', 'deepseek-chat')}]: ").strip()
    if new_model:
        llm_cfg["model"] = new_model

    env_name = input_fn(f"api_key_env [{llm_cfg.get('api_key_env', 'LLM_API_KEY')}]: ").strip() or str(llm_cfg.get("api_key_env") or "LLM_API_KEY")
    llm_cfg["api_key_env"] = env_name

    validate_llm_url(str(llm_cfg.get("base_url") or ""))
    extra_raw = input_fn("extra_body JSON (blank to keep current, '{}' to clear): ").strip()
    if extra_raw:
        parsed_extra = json.loads(extra_raw)
        if not isinstance(parsed_extra, dict):
            raise ValueError("extra_body must be a JSON object.")
        for rk in ("model", "messages", "temperature", "max_tokens"):
            parsed_extra.pop(rk, None)
        llm_cfg["extra_body"] = parsed_extra

    new_key = secret_fn(f"Enter API key for {env_name} (saved to .env, blank to keep existing): ").strip()
    if new_key:
        _upsert_env_key(cfg_path.parent / ".env", env_name, new_key)
        print_fn(f"Saved {env_name} to {cfg_path.parent / '.env'} (never written to config.yaml).")

    if input_fn("Edit token pricing ($/1M)? [y/N]: ").strip().lower() == "y":
        for pk in ("input_per_m", "cached_input_per_m", "output_per_m"):
            val = input_fn(f"  {pk} [{pricing.get(pk, 0.0)}]: ").strip()
            if val:
                pricing[pk] = float(val)

    data["llm"] = llm_cfg
    data["pricing"] = pricing
    _save_yaml_with_backup(cfg_path, data)
    print_fn(f"Saved API settings to {cfg_path}")

    if input_fn("Run live doctor check now? [Y/n]: ").strip().lower() != "n":
        api_key = os.environ.get(env_name, "")
        if not api_key:
            print_fn(f"[FAIL] {env_name} is not set.")
            return
        reply, usage = call_chat_completions(llm_cfg, [{"role": "user", "content": "Reply with OK"}], api_key, max_tokens_override=16)
        print_fn(f"[OK] API responded: {reply.strip()[:40]!r} (tokens={usage})")


def _action_run_all(cfg_path: Path, input_fn: Callable[[str], str], print_fn: Callable[..., None]) -> None:
    cfg_path, did_sync, msg = ensure_synced_config(cfg_path)
    if did_sync:
        print_fn(msg)
    cfg = load_config(cfg_path, require_tickets=True, require_policy=True)
    pick_raw = input_fn("Auto-pick how many replies to draft [10]: ").strip()
    auto_pick = int(pick_raw) if pick_raw else 10
    judge = input_fn("Run advisory LLM judge? [Y/n]: ").strip().lower() != "n"

    a_res = analyze_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"], out_dir=cfg["_meta"]["out_dir"])
    print_fn("\n=== 1. TICKET ANALYSIS ===\n" + a_res["report_text"])

    c_res = run_classify(cfg)
    s_res = summarize_classifications(cfg)
    print_fn(f"\n=== 2. CLASSIFICATION SUMMARY ===\n{c_res['counts']}\n{s_res['report_text']}")
    if c_res["counts"]["flagged"] > 0 or s_res["inconsistent_groups"]:
        print_fn("Review stop triggered. Enter ID=intent overrides now (blank to stop):")
        while True:
            pair = input_fn("  fix ID=intent: ").strip()
            if not pair:
                break
            apply_fixes(cfg, pair.split())
        s_res = summarize_classifications(cfg)
        if s_res["inconsistent_groups"] or "NEEDS_REVIEW" in s_res["counts"]:
            write_manifest(cfg["_meta"]["out_dir"], "run-all", cfg, c_res["counts"], c_res["token_usage"], c_res["prompt_hashes"], c_res["errors"])
            print_fn("Unresolved review items remain; stopping before drafting.")
            return

    d_res = run_draft(cfg, auto_pick=auto_pick, judge=judge)
    print_fn("\n=== 3. DRAFTED REPLIES ===")
    for d in d_res["drafts"].values():
        st = "VALID" if d["valid"] else f"INVALID ({'; '.join(d['validation_errors'])})"
        print_fn(f"[{d['id']} | {d['intent']} | {st} | tries={d['attempts']}] {d['draft_reply']}")

    from .cli import _export_rows
    dest = _export_rows(cfg, None, None, False, None)
    rep = compute_cost_report(cfg)
    print_fn(f"\n=== 4. EXPORT ===\nExported to: {dest}")
    print_fn(f"\n=== 5. COST ===\n{rep['report_text']}")
    total_usage = {k: c_res["token_usage"][k] + d_res["token_usage"][k] for k in c_res["token_usage"]}
    hashes = {**c_res["prompt_hashes"], **d_res["prompt_hashes"]}
    merged_redactions = {k: c_res["security_redactions"].get(k, 0) + d_res["security_redactions"].get(k, 0) for k in set(c_res["security_redactions"]) | set(d_res["security_redactions"])}
    write_manifest(cfg["_meta"]["out_dir"], "run-all", cfg, {**c_res["counts"], **d_res["counts"]}, total_usage, hashes, security_redactions=merged_redactions)
    write_deliverables(cfg)


def _action_fix_review(cfg_path: Path, input_fn: Callable[[str], str], print_fn: Callable[..., None]) -> None:
    cfg = load_config(cfg_path, require_tickets=False)
    print_fn("\n" + summarize_classifications(cfg)["report_text"])
    pairs = input_fn("Enter overrides (ID=intent ... , blank to cancel): ").strip()
    if pairs:
        res = apply_fixes(cfg, pairs.split())
        write_manifest(cfg["_meta"]["out_dir"], "fix", cfg, {"fixed": res["count"]})
        print_fn("Updated: " + ", ".join(res["updated"]))


def _action_eval_cost(cfg_path: Path, input_fn: Callable[[str], str], print_fn: Callable[..., None]) -> None:
    print_fn("\n[a] Sample blank gold CSV  [b] Evaluate gold CSV  [c] Cost report")
    sub = input_fn("Choose [a/b/c]: ").strip().lower()
    if sub == "a":
        cfg = load_config(cfg_path, require_tickets=True)
        n = int(input_fn("Sample size [40]: ").strip() or "40")
        dest = sample_gold_template(cfg, n=n, seed=7)
        print_fn(f"Wrote gold template: {dest}")
    elif sub == "b":
        cfg = load_config(cfg_path, require_tickets=False)
        gold_raw = clean_user_path(input_fn("Gold CSV path: "))
        if gold_raw:
            p = Path(gold_raw)
            gold_p = p if (p.is_absolute() or p.exists()) else resolve_path(cfg["_meta"]["base_dir"], gold_raw)
            print_fn(evaluate_gold(cfg, gold_p)["report_text"])
    elif sub == "c":
        cfg = load_config(cfg_path, require_tickets=False)
        print_fn(compute_cost_report(cfg)["report_text"])


def run_tui(
    config_path: str | Path | None = None,
    input_fn: Callable[[str], str] | None = None,
    secret_fn: Callable[[str], str] | None = None,
    print_fn: Callable[..., None] | None = None,
) -> int:
    """Run the interactive text-based UI loop for file updates, API config, and execution."""
    read_input = input_fn or input
    read_secret = secret_fn or getpass.getpass
    emit = print_fn or print
    cfg_path = Path(config_path).resolve() if config_path else (Path.cwd() / "config.yaml").resolve()
    while True:
        _print_status(cfg_path, emit)
        emit(
            "[1] Update / Select Ticket File & Analyze\n"
            "[2] Update / Select Policy File & Sync Config\n"
            "[3] Configure API Provider / Model / Key (.env) & Test\n"
            "[4] Run Ticket Analysis (analyze)\n"
            "[5] Run Full Pipeline (run-all)\n"
            "[6] Review Summary & Fix Intents (summary / fix)\n"
            "[7] Gold Sampling, Evaluation & Cost Report\n"
            "[8] Switch Active config.yaml Path\n"
            "[0] Exit"
        )
        choice = read_input("\nSelect option: ").strip()
        try:
            if choice in ("0", "q", "exit"):
                return 0
            if choice == "1":
                _action_update_tickets(cfg_path, read_input, emit)
            elif choice == "2":
                _action_update_policy(cfg_path, read_input, emit)
            elif choice == "3":
                _action_configure_api(cfg_path, read_input, read_secret, emit)
            elif choice == "4":
                cfg = load_config(cfg_path, require_tickets=True, require_policy=False)
                rep = analyze_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"], out_dir=cfg["_meta"]["out_dir"])
                emit("\n" + rep["report_text"])
            elif choice == "5":
                _action_run_all(cfg_path, read_input, emit)
            elif choice == "6":
                _action_fix_review(cfg_path, read_input, emit)
            elif choice == "7":
                _action_eval_cost(cfg_path, read_input, emit)
            elif choice == "8":
                new_p = clean_user_path(read_input("Path to config.yaml: "))
                if new_p:
                    cfg_path = Path(new_p).resolve()
            else:
                emit(f"Unknown option: {choice!r}")
        except (ConfigError, LLMError, FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError, yaml.YAMLError) as exc:
            emit(f"\nERROR: {exc}")
    return 0
