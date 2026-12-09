"""Argparse CLI entry point for ticketbot."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from .analyze import analyze_tickets
from .classify import NEEDS_REVIEW, build_classify_system_prompt, run_classify
from .config import ConfigError, clean_user_path, ensure_synced_config, load_config, resolve_path, resolve_ticket_paths
from .cost import compute_cost_report
from .draft import run_draft
from .evalu import apply_fixes, compare_runs, evaluate_gold, sample_gold_template, summarize_classifications
from .io import read_csv, read_json, read_tickets, strip_code_fence, write_export, write_manifest
from .llm import LLMError, call_chat_completions
from .report import write_deliverables
from .security import TAG_ESCAPE_RE, resolve_security_cfg
from .tui import run_tui
from .validate import validate_reply

STARTER_CONFIG = """# ticketbot project configuration (every path is relative to this file)
project: support_project
tickets: {path: tickets.csv, id_column: "", text_column: ""}
policy_file: policy.txt
intents:
  - name: general_inquiry
    description: "Placeholder until policy is synced"
tie_breaks: []
rules: []
reply: {max_words: 80, ascii_only: true, match_customer_language: false, forbidden_patterns: [], allowed_numbers_after: {}, per_intent: {}}
llm: {base_url: https://api.deepseek.com, api_key_env: LLM_API_KEY, model: deepseek-chat, temperature: 0, max_tokens: 400}
pricing: {input_per_m: 0.0, cached_input_per_m: 0.0, output_per_m: 0.0}
redact: {emails: true, phones: true}
export: {format: csv, columns: [id, intent, draft_reply]}
"""


def _resolve_cli_file(base_dir: Path, arg: str) -> Path:
    cleaned = clean_user_path(arg)
    p = Path(cleaned)
    return p if (p.is_absolute() or p.exists()) else resolve_path(base_dir, cleaned)


def _default_config_path(args: argparse.Namespace) -> Path:
    if getattr(args, "config", None):
        return Path(clean_user_path(args.config)).resolve()
    if getattr(args, "tickets", None):
        p = Path(clean_user_path(args.tickets))
        parent = p.resolve().parent if p.exists() else Path.cwd()
        return parent / "config.yaml"
    if getattr(args, "policy", None):
        p = Path(clean_user_path(args.policy))
        parent = p.resolve().parent if p.exists() else Path.cwd()
        return parent / "config.yaml"
    return Path.cwd() / "config.yaml"


def _sync_and_load(args: argparse.Namespace, require_tickets: bool = True, require_policy: bool = False) -> dict[str, Any]:
    cfg_path = _default_config_path(args)
    tickets_arg = getattr(args, "tickets", None)
    policy_arg = getattr(args, "policy", None)
    if tickets_arg or policy_arg or cfg_path.is_file():
        cfg_path, did_sync, msg = ensure_synced_config(cfg_path, tickets_arg=tickets_arg, policy_arg=policy_arg)
        if did_sync:
            print(msg, file=sys.stderr)
    return load_config(cfg_path, require_tickets=require_tickets, require_policy=require_policy)


def _propose_config(cfg_path: Path, policy_text: str, llm_cfg: dict[str, Any], sec_cfg: dict[str, Any] | None = None) -> Path:
    env_name = llm_cfg.get("api_key_env", "LLM_API_KEY")
    api_key = os.environ.get(env_name, "")
    if not api_key:
        raise RuntimeError(f"Set {env_name} to propose config from policy.")
    safe_policy = TAG_ESCAPE_RE.sub("[TAG]", policy_text)
    msgs = [
        {"role": "system", "content": "Given a support policy inside <POLICY>...</POLICY>, propose YAML with keys: intents ([{name, description}]), tie_breaks ([str]), and reply (max_words, per_intent). Return ONLY valid YAML."},
        {"role": "user", "content": f"<POLICY>\n{safe_policy}\n</POLICY>"},
    ]
    raw, _ = call_chat_completions({"base_url": llm_cfg.get("base_url", "https://api.deepseek.com"), "model": llm_cfg.get("model", "deepseek-chat"), "temperature": 0}, msgs, api_key, max_tokens_override=2000, security_cfg=sec_cfg)
    proposed = yaml.safe_load(strip_code_fence(raw))
    out_path = cfg_path.parent / "config.proposed.yaml"
    header = "# HUMAN REVIEW REQUIRED: Auto-proposed from policy. Inspect and merge manually; never auto-applied.\n"
    out_path.write_text(header + yaml.safe_dump(proposed, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def _cmd_init(args: argparse.Namespace) -> int:
    cfg_path = _default_config_path(args)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg_path.exists():
        print(f"Existing config preserved (never overwritten): {cfg_path}")
    else:
        cfg_path.write_text(STARTER_CONFIG, encoding="utf-8")
        print(f"Created starter config: {cfg_path}")
    policy_path = _resolve_cli_file(cfg_path.parent, args.policy) if args.policy else (cfg_path.parent / "policy.txt")
    if policy_path.is_file() and args.propose:
        cfg_dict = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        proposed = _propose_config(cfg_path, policy_path.read_text(encoding="utf-8"), cfg_dict.get("llm") or {}, resolve_security_cfg(cfg_dict))
        print(f"Wrote LLM proposal to {proposed}. HUMAN MUST REVIEW before merging into {cfg_path.name}.")
    elif policy_path.is_file():
        print(f"Policy found at {policy_path}. Pass --propose or run `ticketbot sync` to populate from policy.")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(_default_config_path(args), require_tickets=True, require_policy=False)
    print(f"[OK] Config valid: {cfg['_meta']['config_path']}")
    tickets = read_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"])
    print(f"[OK] Tickets readable: {len(tickets)} rows")
    if cfg["_meta"]["policy_path"]:
        print(f"[OK] Policy readable: {cfg['_meta']['policy_path']}")
    env_name = cfg["llm"]["api_key_env"]
    api_key = os.environ.get(env_name, "")
    if not api_key:
        print(f"[FAIL] API key env var '{env_name}' is not set.")
        return 1
    print(f"[OK] API key env var '{env_name}' is set (value hidden).")
    reply, usage = call_chat_completions(cfg["llm"], [{"role": "user", "content": "Reply with OK"}], api_key, max_tokens_override=16)
    print(f"[OK] Test LLM call succeeded: {reply.strip()[:40]!r} (tokens: {usage})")
    write_manifest(cfg["_meta"]["out_dir"], "doctor", cfg, {"tickets": len(tickets)}, usage)
    return 0


def _export_rows(
    cfg: dict[str, Any], fmt: str | None, cols_arg: str | None, force: bool, output_arg: str | None, write_deliverables_flag: bool = True
) -> Path:
    out_dir: Path = cfg["_meta"]["out_dir"]
    cls_path = out_dir / "classified.csv"
    if not cls_path.is_file():
        raise FileNotFoundError(f"No classified file at {cls_path}. Run `classify` first.")
    rows, drafts = read_csv(cls_path), read_json(out_dir / "drafts.json", default={}) or {}
    allowed, reply_cfg = set(cfg["_meta"]["intent_names"]), cfg.get("reply") or {}

    issues: list[str] = []
    for r in rows:
        if r["intent"] not in allowed:
            issues.append(f"Ticket {r['id']} has invalid intent '{r['intent']}'.")
        d = drafts.get(r["id"])
        if d is not None:
            errs = validate_reply(d.get("draft_reply", ""), r["intent"], r["text"], reply_cfg)
            if errs or not d.get("valid"):
                issues.append(f"Draft {r['id']} failed validation: {'; '.join(errs or d.get('validation_errors', []))}")
    if issues and not force:
        raise RuntimeError("Export refused (use --force to override):\n- " + "\n- ".join(issues[:10]))

    exp_cfg = cfg.get("export") or {}
    chosen_fmt = fmt or exp_cfg.get("format") or "csv"
    fields = [c.strip() for c in cols_arg.split(",") if c.strip()] if cols_arg else list(exp_cfg.get("columns") or ["id", "intent", "draft_reply"])
    col_names = dict(exp_cfg.get("column_names") or {})
    if "id" not in col_names and not exp_cfg.get("column_names"):
        col_names["id"] = cfg["tickets"]["id_column"]
    headers = [col_names.get(f, f) for f in fields]

    out_rows = []
    for r in rows:
        rec = {"id": r["id"], "text": r["text"], "intent": r["intent"], "source": r["source"], "draft_reply": (drafts.get(r["id"]) or {}).get("draft_reply", "")}
        out_rows.append({col_names.get(f, f): rec.get(f, "") for f in fields})

    dest = Path(clean_user_path(output_arg)) if output_arg else (out_dir / f"export.{chosen_fmt.lower()}")
    write_export(dest, chosen_fmt, out_rows, headers)
    if write_deliverables_flag:
        prev_manifest = read_json(out_dir / "manifest.json", default={}) or {}
        prev_redactions = (prev_manifest.get("security") or {}).get("redactions") or {}
        write_manifest(out_dir, "export", cfg, {"exported": len(out_rows), "forced": int(force)}, errors=issues if force else [], security_redactions=prev_redactions)
        write_deliverables(cfg)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ticketbot", description="Config-driven support ticket agent CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add(name: str, desc: str, accept_inputs: bool = False) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=desc)
        p.add_argument("--config", help="Path to project config.yaml (defaults to ./config.yaml)")
        if accept_inputs:
            p.add_argument("--tickets", help="Ticket file path or glob (.csv, .jsonl, .xlsx)")
            p.add_argument("--policy", help="Support policy file path")
        return p

    p_init = _add("init", "Scaffold a new project folder and optional LLM proposal.")
    p_init.add_argument("--policy", help="Optional policy file path for --propose")
    p_init.add_argument("--propose", action="store_true", help="Propose config.proposed.yaml via LLM")
    _add("sync", "Sync/update config.yaml from policy and ticket files.", accept_inputs=True)
    _add("analyze", "Inspect raw ticket files before classifying.", accept_inputs=True)
    _add("doctor", "Verify config, files, API key, and run one tiny test call.")
    _add("classify", "Classify tickets with rules + cache + LLM.", accept_inputs=True).add_argument("--workers", type=int, default=8)
    _add("summary", "Show intent counts and inconsistent normalized-text groups.")
    _add("fix", "Manually override intents (ID=intent ...).").add_argument("pairs", nargs="+")
    p_smp = _add("sample", "Create a blank gold-label CSV template.")
    p_smp.add_argument("--n", type=int, default=40); p_smp.add_argument("--seed", type=int, default=7); p_smp.add_argument("--output")
    p_ev = _add("eval", "Evaluate against gold CSV or compare two runs.")
    p_ev.add_argument("--gold"); p_ev.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    p_dft = _add("draft", "Draft replies with code-validator loop.")
    p_dft.add_argument("--ids"); p_dft.add_argument("--auto-pick", type=int); p_dft.add_argument("--judge", action="store_true")
    p_exp = _add("export", "Export classified tickets and drafts.")
    p_exp.add_argument("--format", choices=["csv", "xlsx", "json"]); p_exp.add_argument("--columns"); p_exp.add_argument("--output"); p_exp.add_argument("--force", action="store_true")
    _add("cost", "Report observed cost per 1,000 tickets from API usage.")
    _add("ui", "Launch interactive Text-Based User Interface (TUI).")
    p_all = _add("run-all", "Analyze, sync, classify, summary, draft, export, and cost.", accept_inputs=True)
    p_all.add_argument("--workers", type=int, default=8); p_all.add_argument("--auto-pick", type=int, default=10); p_all.add_argument("--judge", action="store_true")

    raw_argv = sys.argv[1:] if argv is None else argv
    if not raw_argv:
        return run_tui()
    args = parser.parse_args(raw_argv)
    try:
        if args.command == "ui":
            return run_tui(args.config)
        if args.command == "init":
            return _cmd_init(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "sync":
            cfg_path = _default_config_path(args)
            cfg_path, _, msg = ensure_synced_config(cfg_path, tickets_arg=args.tickets, policy_arg=args.policy, force_sync=True)
            cfg = load_config(cfg_path, require_tickets=False)
            write_manifest(cfg["_meta"]["out_dir"], "sync", cfg, {"intents": len(cfg["intents"])})
            print(f"{msg} ({cfg_path})")
            return 0
        if args.command == "analyze":
            cfg_path = _default_config_path(args)
            if args.tickets and not cfg_path.is_file():
                t_paths = resolve_ticket_paths(Path.cwd(), args.tickets) if any(c in args.tickets for c in "*?[") else [_resolve_cli_file(Path.cwd(), args.tickets)]
                rep = analyze_tickets(t_paths, out_dir=cfg_path.parent / "out")
            else:
                cfg = _sync_and_load(args, require_tickets=True)
                rep = analyze_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"], out_dir=cfg["_meta"]["out_dir"])
                write_manifest(cfg["_meta"]["out_dir"], "analyze", cfg, {"rows": rep["total_rows"]})
            print(rep["report_text"])
            return 0
        if args.command == "classify":
            cfg = _sync_and_load(args, require_tickets=True)
            res = run_classify(cfg, workers=args.workers)
            write_manifest(cfg["_meta"]["out_dir"], "classify", cfg, res["counts"], res["token_usage"], res["prompt_hashes"], res["errors"], res["security_redactions"])
            print(f"Classified {res['counts']['total']} tickets: {res['counts']}")
        elif args.command == "summary":
            cfg = load_config(_default_config_path(args), require_tickets=False)
            res = summarize_classifications(cfg)
            write_manifest(cfg["_meta"]["out_dir"], "summary", cfg, res["counts"])
            print(res["report_text"])
        elif args.command == "fix":
            cfg = load_config(_default_config_path(args), require_tickets=False)
            res = apply_fixes(cfg, args.pairs)
            write_manifest(cfg["_meta"]["out_dir"], "fix", cfg, {"fixed": res["count"]})
            print("Updated:", ", ".join(res["updated"]))
        elif args.command == "sample":
            cfg = load_config(_default_config_path(args))
            dest = sample_gold_template(cfg, args.n, args.seed, Path(args.output) if args.output else None)
            write_manifest(cfg["_meta"]["out_dir"], "sample", cfg, {"sample_n": args.n, "seed": args.seed})
            print(f"Wrote gold template: {dest}")
        elif args.command == "eval":
            cfg = load_config(_default_config_path(args), require_tickets=False)
            if args.compare:
                res = compare_runs(Path(args.compare[0]), Path(args.compare[1]))
                write_manifest(cfg["_meta"]["out_dir"], "eval_compare", cfg, {"changes": len(res["changes"])})
            elif args.gold:
                res = evaluate_gold(cfg, _resolve_cli_file(cfg["_meta"]["base_dir"], args.gold))
                write_manifest(cfg["_meta"]["out_dir"], "eval", cfg, {"total": res["total"], "correct": res["correct"]})
            else:
                raise ValueError("Specify --gold PATH or --compare RUN_A RUN_B.")
            print(res["report_text"])
        elif args.command == "draft":
            cfg = load_config(_default_config_path(args), require_tickets=False, require_policy=True)
            ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
            res = run_draft(cfg, ids=ids, auto_pick=args.auto_pick, judge=args.judge)
            write_manifest(cfg["_meta"]["out_dir"], "draft", cfg, res["counts"], res["token_usage"], res["prompt_hashes"], res["errors"], res["security_redactions"])
            for d in res["drafts"].values():
                st = "VALID" if d["valid"] else f"INVALID ({'; '.join(d['validation_errors'])})"
                print(f"[{d['id']} | {d['intent']} | {st} | tries={d['attempts']}] {d['draft_reply']}")
                if "advisory_judge" in d:
                    print(f"  {d['advisory_judge']}")
            return 0 if res["counts"]["invalid"] == 0 else 1
        elif args.command == "export":
            cfg = load_config(_default_config_path(args), require_tickets=False)
            print(f"Exported to: {_export_rows(cfg, args.format, args.columns, args.force, args.output)}")
        elif args.command == "cost":
            cfg = load_config(_default_config_path(args), require_tickets=False)
            rep = compute_cost_report(cfg)
            write_manifest(cfg["_meta"]["out_dir"], "cost", cfg, {"classified": rep["classified_tickets"], "drafted": rep["drafted_tickets"]})
            print(rep["report_text"])
        elif args.command == "run-all":
            cfg = _sync_and_load(args, require_tickets=True, require_policy=True)
            a_res = analyze_tickets(cfg["_meta"]["ticket_paths"], cfg["tickets"]["id_column"], cfg["tickets"]["text_column"], out_dir=cfg["_meta"]["out_dir"])
            print("=== 1. TICKET ANALYSIS ===\n" + a_res["report_text"])
            c_res = run_classify(cfg, workers=args.workers)
            s_res = summarize_classifications(cfg)
            print(f"\n=== 2. CLASSIFICATION SUMMARY ===\nClassified {c_res['counts']['total']} tickets: {c_res['counts']}\n{s_res['report_text']}")
            if c_res["counts"]["flagged"] > 0 or s_res["inconsistent_groups"]:
                write_manifest(cfg["_meta"]["out_dir"], "run-all", cfg, c_res["counts"], c_res["token_usage"], c_res["prompt_hashes"], c_res["errors"], c_res["security_redactions"])
                print(f"HUMAN REVIEW STOP: Fix {NEEDS_REVIEW} or inconsistent labels with `ticketbot fix`, then rerun.")
                return 2
            d_res = run_draft(cfg, auto_pick=args.auto_pick, judge=args.judge)
            total_usage = {k: c_res["token_usage"][k] + d_res["token_usage"][k] for k in c_res["token_usage"]}
            hashes = {**c_res["prompt_hashes"], **d_res["prompt_hashes"]}
            merged_redactions = {k: c_res["security_redactions"].get(k, 0) + d_res["security_redactions"].get(k, 0) for k in set(c_res["security_redactions"]) | set(d_res["security_redactions"])}
            print("\n=== 3. DRAFTED REPLIES ===")
            for d in d_res["drafts"].values():
                st = "VALID" if d["valid"] else f"INVALID ({'; '.join(d['validation_errors'])})"
                print(f"[{d['id']} | {d['intent']} | {st} | tries={d['attempts']}] {d['draft_reply']}")
                if "advisory_judge" in d:
                    print(f"  {d['advisory_judge']}")
            if d_res["counts"]["invalid"] > 0:
                write_manifest(cfg["_meta"]["out_dir"], "run-all", cfg, d_res["counts"], total_usage, hashes, d_res["errors"], merged_redactions)
                print("HUMAN REVIEW STOP: Some drafts failed validation; inspect out/drafts.json.")
                return 2
            dest = _export_rows(cfg, None, None, False, None, write_deliverables_flag=False)
            rep = compute_cost_report(cfg)
            print(f"\n=== 4. EXPORT ===\nExported to: {dest}")
            print(f"\n=== 5. COST & PROMPTS ===\n{rep['report_text']}\nSecurity filtered (counts): {merged_redactions}\nPrompt hashes: {hashes}\nClassifier system prompt:\n{build_classify_system_prompt(cfg)}")
            write_manifest(cfg["_meta"]["out_dir"], "run-all", cfg, {**c_res["counts"], **d_res["counts"]}, total_usage, hashes, security_redactions=merged_redactions)
            write_deliverables(cfg)
    except (ConfigError, LLMError, FileNotFoundError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0
