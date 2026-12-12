# Talent Market Scout Agent

A LangGraph-powered Talent Market Intelligence Agent that turns natural-language hiring queries into **verifiable, structured market briefs** (JSON + Markdown) backed by live Adzuna job postings and deterministic Python analytics.

## Key Engineering Choices

- **Hybrid Deterministic + LLM Architecture:** All numerical metrics (median, P10/P25/P75/P90, IQR, employer pay disclosure rate, recency buckets, deduplication rate, and confidence score) are computed deterministically in Python (`src/analytics.py`). The LLM (`src/llm.py` + `src/nodes/`) is strictly scoped to query parsing, search planning, and grounded narrative synthesis via Pydantic `with_structured_output()`, with retry and fallback-model support.
- **Domain Guard (`reject_node`):** Out-of-scope or non-hiring prompts are intercepted at intake and routed to `reject_node` instead of wasting search calls or generating misleading market metrics.
- **Human-in-the-Loop (HITL) Clarification:** Ambiguous or overly broad requests (e.g., `"Engineer in India"`) pause cleanly via LangGraph `interrupt()` backed by `InMemorySaver` and resume with `Command(resume=...)`—with zero LLM calls inside the interrupt node to keep resumes idempotent.
- **Cross-Run User Memory (`InMemoryStore`):** User preferences (such as target display currency keyed by `user_id`) persist across runs via LangGraph `Store` helpers in `src/nodes/memory.py`.
- **Bounded Search-Broadening Loop:** If initial deduplicated postings fall below the minimum threshold (`< 15`), a conditional edge routes through `broaden_node` (Step 1: relax seniority prefix + expand lookback to 90 days locally; Step 2: widen city to parent state/country) and caps strictly at **2 retries** to guarantee termination (skipping retries immediately on fatal credential errors).
- **Resilient Tooling & Offline Mode:** Adzuna requests use exponential backoff on HTTP 429/5xx and timeouts, fail fast on 401/403, deduplicate by ID and normalized `(title, company, location)` preferring employer-reported salaries, and support full `--mock` / `SCOUT_MOCK_MODE=true` execution for deterministic offline runs and tests.
- **CLI & Web UI:** Supports both an interactive CLI (`app.py`) and a FastAPI + Server-Sent Events web interface (`src/api.py` serving `frontend/`) that handles live clarification pauses and preference persistence.

## Architecture (LangGraph `StateGraph`)

```mermaid
flowchart TD
    START([START]) --> intake[intake_node<br/>Parse query, domain guard & detect ambiguity]
    intake -->|out of domain| reject[reject_node<br/>Refuse off-topic queries]
    reject --> END([END])
    intake -->|needs_clarification = True| clarify[clarify_node<br/>HITL interrupt & Command resume]
    clarify --> intake
    intake -->|needs_clarification = False| plan[plan_node<br/>Build paginated SearchPlan]
    plan --> fetch[fetch_node<br/>Adzuna API + retries + cumulative dedupe]
    fetch -->|not fatal AND deduped < 15 AND retry_count < 2| broaden[broaden_node<br/>Relax seniority / window / region]
    broaden --> fetch
    fetch -->|fatal_error OR deduped >= 15 OR retry_count >= 2| analyze[analyze_node<br/>Deterministic salary, volume, skills & confidence]
    analyze --> brief[brief_node<br/>Structured MarketBrief JSON + Markdown]
    brief --> END
```

## Project Structure

```text
talent-market-scout-agent/
├── app.py                     # CLI runner (supports --mock, HITL prompts, traces)
├── requirements.txt           # Python dependencies
├── .env.example               # Placeholder environment variables
├── README.md
├── frontend/                  # Minimal web UI served by FastAPI
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/
│   ├── __init__.py
│   ├── api.py                 # FastAPI + SSE server & static frontend mount
│   ├── state.py               # TypedDict AgentState + Pydantic schemas
│   ├── llm.py                 # ChatOpenAI setup, structured-output & fallback helpers
│   ├── tools.py               # Adzuna @tool, retries, and deduplication helpers
│   ├── analytics.py           # Deterministic salary, volume, skills & confidence math
│   ├── graph.py               # StateGraph wiring, InMemorySaver & InMemoryStore
│   └── nodes/                 # Graph nodes grouped by responsibility
│       ├── __init__.py        # Re-exports nodes and helpers for graph & tests
│       ├── memory.py          # User preference lookup/save in LangGraph Store
│       ├── parse.py           # intake_node, clarify_node, reject_node
│       ├── plan.py            # plan_node & SearchPlan tool-call construction
│       ├── search.py          # fetch_node & broaden_node
│       └── narrative.py       # analyze_node, brief_node & Markdown rendering
├── tests/                     # Pytest suite (analytics, tools, graph, web API)
│   ├── __init__.py
│   ├── test_analytics.py
│   ├── test_graph.py
│   ├── test_tools.py
│   └── test_web_app.py
└── samples/                   # Sample runs (JSON + Markdown briefs)
    ├── sample_1_clear_backend_india.json
    ├── sample_1_clear_backend_india.md
    ├── sample_2_hitl_engineer_india.json
    ├── sample_2_hitl_engineer_india.md
    ├── sample_3_niche_rust_bengaluru.json
    └── sample_3_niche_rust_bengaluru.md
```

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. Configure environment variables by copying `.env.example` to `.env` and filling in your keys (`OPENAI_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`). For offline runs without API keys, set `SCOUT_MOCK_MODE=true` or pass `--mock` to the CLI.

## Running

### CLI (`app.py`)

```bash
# Offline mock run with node execution trace
python app.py -q "Senior Backend Engineer in Bengaluru" --mock --show-trace

# Live API run
python app.py -q "Senior Backend Engineer in Bengaluru"

# Persist user currency preference across runs and export brief files
python app.py -q "Data Engineer in Hyderabad" --mock --user-id alice --currency USD --save-prefix out/data_hyd
```

### Web App (`src.api`)

Start the FastAPI server (set `SCOUT_MOCK_MODE=true` for offline mode):

```bash
# Offline mock mode (Windows PowerShell):
$env:SCOUT_MOCK_MODE = "true"
uvicorn src.api:app --host 127.0.0.1 --port 8000

# Or run the module entrypoint directly:
python -m src.api
```

Then open <http://127.0.0.1:8000> in your browser. Key API endpoints include `GET /health`, `GET /api/config`, `GET /api/preferences`, `POST /api/runs`, and `POST /api/runs/{thread_id}/resume`.

### Tests

```bash
pytest -v
```
