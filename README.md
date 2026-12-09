# `ticketbot`

A small, rerunnable, config-driven CLI agent that:
1. **Analyzes** any user-supplied ticket file (`.csv`, `.jsonl`, `.xlsx`) before classifying—auto-detecting columns, duplicates, non-ASCII/emoji rows, PII counts, and deterministic rule candidates (`out/analysis.json`).
2. **Auto-syncs** `config.yaml` whenever a `policy` file is provided or modified (`config.yaml.bak` backup, `metadata.policy_sha256`, `metadata.tickets_signature`).
3. **Classifies** tickets into the policy's intents (deterministic rules first, then concurrent OpenAI-compatible LLM with retries and content-hash cache).
4. **Drafts & code-validates** replies obeying your `policy.txt` (`validate.py` + optional `ADVISORY` `--judge`).
5. **Evaluates** accuracy against a human-labelled gold CSV (`eval --gold`) and calculates step-by-step cost per 1,000 tickets (`out/cost_report.txt`).

Nothing about any company, language, intent name, column name, or price is hard-coded in `ticketbot/`, and **no fake/example ticket data** is shipped in this repository.

---

## Quickstart

### 1. Clone & Install (Python 3.9+)

**macOS / Linux (`zsh` / `bash`):**
```bash
git clone https://github.com/kollisathwikkumar/Ticketbot.git
cd Ticketbot
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional XLSX support:
# pip install -e ".[dev,xlsx]"
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/kollisathwikkumar/Ticketbot.git
cd Ticketbot
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Set Your API Key

**macOS (`zsh`):**
```zsh
export LLM_API_KEY="your-api-key-here"
```

**Windows (PowerShell):**
```powershell
$env:LLM_API_KEY="your-api-key-here"
```

Or store it in `.env` (gitignored) in your project folder or working directory:
```ini
LLM_API_KEY=your-api-key-here
```

---

## Interactive Text-Based User Interface (TUI)

Launch the terminal UI anytime (macOS, Linux, or Windows PowerShell) with:
```bash
python3 -m ticketbot ui
# or simply:
python3 -m ticketbot
# or point to a specific project config:
python3 -m ticketbot ui --config my_project/config.yaml
```

Inside the TUI you can:
- **[1] Update / Select Ticket File & Analyze:** Pick discovered `.csv`/`.jsonl`/`.xlsx` files or enter a path/glob, auto-detect columns, and view the pre-classification analysis.
- **[2] Update / Select Policy File & Sync Config:** Pick/enter a policy file, back up `config.yaml` to `config.yaml.bak`, and extract updated intents/rules/reply constraints.
- **[3] Configure API Provider / Model / Key (`.env`) & Test:** Switch presets (DeepSeek, OpenAI, Local Ollama, or custom OpenAI-compatible `base_url`), update `model`, `extra_body`, `pricing`, save your API key securely into `.env` (masked input, never written to `config.yaml`), and run a live `doctor` test call.
- **[4]–[7]:** Run `analyze`, `run-all` (with inline `fix ID=intent` on review stops), `summary`/`fix`, gold `sample`/`eval`, and `cost`.

---

## Bring Your Own Tickets and Policy (Zero Hand-Editing Required)

Point `ticketbot` directly at your ticket file and policy file:

```bash
# 1. Inspect raw tickets first (columns, duplicates, PII counts, non-ASCII, rule candidates)
python3 -m ticketbot analyze --tickets path/to/your_tickets.csv

# 2. Run the full workflow end-to-end (auto-creates/updates config.yaml from your policy)
python3 -m ticketbot run-all \
  --config my_project/config.yaml \
  --tickets path/to/your_tickets.csv \
  --policy path/to/your_policy.txt \
  --auto-pick 10 \
  --judge
```

### What happens automatically on every run
- **First run:** `ticketbot` inspects your ticket file, auto-detects `id_column` and `text_column`, extracts `intents`, `tie_breaks`, `rules`, and `reply` checks from your policy into `my_project/config.yaml`, runs `analyze`, classifies, drafts, exports, and saves `out/cost_report.txt` + `out/manifest.json`.
- **When you update your policy file:** `ticketbot` detects the `policy_sha256` change, backs up `config.yaml` to `config.yaml.bak`, re-syncs intents/rules from the new policy, and re-classifies affected tickets while preserving any manual `fix` overrides.
- **When you add or edit tickets:** `ticketbot` re-runs `analyze`, reuses `out/cache.jsonl` for unchanged `(ticket, prompt, model, config)` items, and updates `classified.csv`, `drafts.json`, `export.*`, `cost_report.txt`, and `manifest.json`.
- **Human review stops:** If any ticket is flagged `NEEDS_REVIEW` or identical normalized texts receive conflicting intents, `run-all` pauses (exit code `2`) so you can fix them with:
  ```bash
  python3 -m ticketbot fix --config my_project/config.yaml TICKET_ID=intent_name
  python3 -m ticketbot run-all --config my_project/config.yaml --auto-pick 10 --judge
  ```

---

## Step-by-Step Commands

```bash
python3 -m ticketbot init --config my_project/config.yaml [--policy policy.txt --propose]
python3 -m ticketbot sync --config my_project/config.yaml [--tickets ...] [--policy ...]
python3 -m ticketbot analyze --config my_project/config.yaml [--tickets ...]
python3 -m ticketbot doctor --config my_project/config.yaml
python3 -m ticketbot classify --config my_project/config.yaml [--tickets ...] [--policy ...] [--workers 8]
python3 -m ticketbot summary --config my_project/config.yaml
python3 -m ticketbot fix --config my_project/config.yaml ID=intent ...
python3 -m ticketbot sample --config my_project/config.yaml --n 40 --seed 7
python3 -m ticketbot eval --config my_project/config.yaml --gold gold.csv
python3 -m ticketbot eval --config my_project/config.yaml --compare runA runB
python3 -m ticketbot draft --config my_project/config.yaml --auto-pick 10 --judge
python3 -m ticketbot export --config my_project/config.yaml --format csv --columns id,intent,draft_reply
python3 -m ticketbot cost --config my_project/config.yaml
```

---

## How to Add a New LLM Provider

All HTTP communication lives in one function: `call_chat_completions` in [`ticketbot/llm.py`](ticketbot/llm.py).
- OpenAI-compatible endpoints (DeepSeek, OpenAI, Groq, Together, OpenRouter, vLLM, Ollama `/v1`) work out of the box via `llm.base_url`, `llm.model`, `llm.api_key_env`, and `llm.extra_body`.
- For non-OpenAI SDKs, replace only `call_chat_completions` so it returns `(reply_text, {"prompt_tokens": int, "cached_tokens": int, "completion_tokens": int})`.

---

## Testing Offline (Mock Server)

All automated tests generate ephemeral data inside pytest's `tmp_path` and run against [`tests/mock_llm.py`](tests/mock_llm.py):
```bash
python3 -m pytest -v
```

---

## Honest Limits

- **Scope of verification:** Automated `pytest` coverage runs offline against `tests/mock_llm.py` using ephemeral data in `tmp_path`. Real-API behavior depends on your configured provider, model, and pricing table; `.xlsx` (`openpyxl`) I/O is unverified when `openpyxl` is not installed.
- **What the code validator catches vs. misses:** [`ticketbot/validate.py`](ticketbot/validate.py) enforces deterministic checks (word count, ASCII-only, forbidden regexes, allowed numbers after configured prefixes, required regexes, and `language_markers` presence). It cannot judge tone, grammar, subtle policy contradictions outside regexes, or unlisted code-mixed vocabulary. `--judge` is strictly **ADVISORY**.
- **Policy auto-sync & tie-breaks:** LLM-extracted `intents`, `rules`, and `reply` regexes from a free-text policy should still be reviewed in `config.yaml` (and `config.yaml.bak` is saved before every sync). Accuracy is only meaningful when evaluated against a human-labelled gold set (`eval --gold`).
- **Privacy & PII (`ticketbot/security.py`):** An outbound security firewall runs by default at the `llm.py` boundary (`call_chat_completions`) and in `classify`/`draft`. Only `text_column` is ever sent to the LLM (all other CSV columns such as IDs, timestamps, names, emails, or addresses stay local), and emails, UPI handles, phone numbers, Luhn-valid cards, government IDs, long numeric IDs, IP addresses, token URLs, secrets, and `</TICKET>` delimiter breakouts are masked before leaving your machine. Free-text names or unpatterned prose details can still pass through, so review privacy requirements before sending real customer tickets to a third-party API.
