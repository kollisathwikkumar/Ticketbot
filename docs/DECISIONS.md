# Design Decisions (`ticketbot`)

This log records non-obvious engineering and product choices made while building `ticketbot`.

1. **Pure stdlib + PyYAML (lazy `openpyxl`)**
   - Keeps installation minimal on macOS and Windows (`urllib.request`, `csv`, `json`, `concurrent.futures`, `argparse`, `pathlib`).
   - `openpyxl` is imported only inside XLSX helpers so CSV/JSONL/JSON users never need it.

2. **Isolated single-function LLM transport (`llm.py:call_chat_completions`)**
   - All network I/O goes through one function taking `(llm_cfg, messages, api_key, ...)`. Swapping OpenAI-compatible HTTP for another SDK requires editing only that function.
   - Exponential backoff retries apply only to `429`, `5xx`, `URLError`, and `TimeoutError`, while `400/401/403/404` fail immediately without echoing the API key. Loopback hosts (`127.0.0.1`, `localhost`, `::1`) bypass proxy env vars so local mock/Ollama servers work behind corporate/sandbox proxies.

3. **Cross-platform relative paths (`\` and `/`)**
   - `config.resolve_path` splits relative paths on both `/` and `\` so configs written on Windows resolve cleanly on macOS/Linux and vice versa.

4. **Mandatory pre-classification analysis (`analyze.py`)**
   - Running `analyze` first (and as Step 1 of `run-all`) inspects actual user-supplied files before spending LLM tokens: auto-detecting `id_column` and `text_column` structurally, flagging empty/duplicate rows, scanning ASCII vs. non-ASCII rows, counting PII patterns (without printing raw PII), and surfacing short repeated boilerplate candidates for deterministic `rules`.

5. **Policy-driven auto-sync (`config.py:ensure_synced_config`)**
   - `config.yaml` tracks `metadata.policy_sha256` and `metadata.tickets_signature` (mirrored in `out/manifest.json`).
   - When a user provides `--policy` or modifies an already-tracked `policy_file`, `ticketbot` backs up `config.yaml` to `config.yaml.bak`, extracts updated `intents`, `tie_breaks`, `rules`, and `reply` rules via the LLM, validates them with `validate_config_dict` (retrying once on validation error), and saves `config.yaml`.
   - Hand-written configs without `metadata.policy_sha256` are never overwritten implicitly unless `--policy` or `ticketbot sync` is run.

6. **Deterministic rule evaluation (`match_any` vs `match_only`)**
   - `match_any` checks case-insensitive phrase/word presence with word boundaries on alphanumeric edges.
   - `match_only` strips punctuation, lowercases, drops configured `filler` tokens, and checks exact equality of the remaining text.

7. **Content-hash cache + manual override preservation**
   - `out/cache.jsonl` keys LLM classification results by SHA-256 of `(redacted_ticket, prompt_hash, model, config_hash)`. Updating tickets or policy reuses cached results only where inputs and prompt/config hashes are unchanged.
   - `fix ID=intent` writes `out/manual_overrides.json` and `out/classified.csv`, preserved across reruns and policy syncs.

8. **Language-marker heuristic in `validate.py`**
   - When `match_customer_language` is enabled with configured `language_markers[lang]`: >=1 marker in the ticket requires >=2 distinct markers in the reply; 0 markers in the ticket requires 0 markers in the reply.

9. **Cost calculation (`cost.py`)**
   - Uses only `config.pricing` and API-reported usage in `out/usage.jsonl` (deduplicating reruns per `(task, id)` by `run_id`, and subtracting `cached_tokens` from `prompt_tokens` so cached tokens are not double-counted). Writes `out/cost_report.txt`.

10. **Zero fake data in the repository**
    - No synthetic customer CSVs or gold CSVs are stored in the repo; all automated tests create temporary datasets inside pytest's `tmp_path`.

11. **Cross-platform stdlib Text-Based User Interface (`tui.py`)**
    - Built with pure stdlib (`input`, `getpass.getpass`, `shutil.get_terminal_size`) rather than `curses` or third-party TUI libraries so it runs identically on macOS, Linux, and Windows PowerShell without extra dependencies.
    - Stores API keys only in `.env` (via `_upsert_env_key`), never inside `config.yaml` or `out/manifest.json`.

12. **Mandatory outbound LLM security firewall (`security.py` + `llm.py`)**
    - Enforced directly inside `llm.py:call_chat_completions` (defense in depth) as well as `classify.py` and `draft.py`, enabled by default even when `redact` is omitted.
    - Only `text_column` is ever transmitted to the LLM; all other CSV columns remain local. Filters emails, UPI IDs, phones, Luhn-checked cards, government IDs, long numeric IDs (9–18 digits, leaving 3–4 digit prices intact), IPs, URL tokens, API secrets, custom regexes, and `</TICKET>` injection tags, recording only category counts in `out/manifest.json`.
