# Talent Market Scout Agent

A LangGraph-powered Talent Market Intelligence Agent that turns natural-language hiring queries into **verifiable, structured market briefs** (JSON + Markdown) backed by live Adzuna job postings and deterministic Python analytics.

## Key Engineering Choices

- **Hybrid Deterministic + LLM Architecture:** All numerical metrics (median, P10/P25/P75/P90, IQR, employer pay disclosure rate, recency buckets, deduplication rate, and confidence score) are computed deterministically in Python (`src/analytics.py`). The LLM (`src/llm.py` + `src/prompts.py` + `src/nodes/`) is strictly scoped to query parsing, search planning, and grounded narrative synthesis via Pydantic `with_structured_output()` / tool calling, with retries, fallback-model routing, and deterministic validation/fallbacks.
- **Prompt Injection & Grounding Guardrails:** `src/prompts.py` separates roles, inputs, rules, and exact output schemas, and wraps untrusted user queries and Adzuna job listing text in sanitized data tags. Code validators reject malformed plans, invalid countries/currencies, hallucinated numbers, or fabricated salaries when sample size is zero.
- **No Guessing on Missing Role or Location (`clarify_node`):** Ambiguous, overly broad, or location-less requests pause cleanly via LangGraph `interrupt()` backed by `InMemorySaver` and resume with `Command(resume=...)`—with zero LLM calls inside `clarify_node`. If required role or location details remain missing after clarification, the run terminates cleanly via `reject_node` instead of guessing.
- **Domain Guard (`reject_node`):** Off-topic prompts and preference-only updates are intercepted at intake and routed to `reject_node` without calling Adzuna.
- **Cross-Run User Memory (`InMemoryStore`):** User preferences (such as preferred display currency keyed by `user_id`) persist across runs via LangGraph `Store` helpers in `src/nodes/memory.py`.
- **Bounded Search-Broadening Loop:** If deduplicated postings fall below `MIN_POSTINGS_THRESHOLD` (`15`), a conditional edge routes through `broaden_node` (Step 1: relax seniority prefix + expand lookback to 90 days locally; Step 2: widen city to parent state/country) and caps strictly at **2 retries** (skipping retries on fatal credential/config errors).
- **CLI & Web UI:** Supports an interactive CLI (`app.py`) and a FastAPI + Server-Sent Events web interface (`src/api.py` serving `frontend/`).

## Architecture (LangGraph `StateGraph`)

```mermaid
flowchart TD
    START([START]) --> intake[intake_node<br/>Parse query, domain guard, Store prefs & ambiguity check]
    intake -->|out of domain / unresolved| reject[reject_node<br/>Stop cleanly without searching]
    reject --> END([END])
    intake -->|needs_clarification = True| clarify[clarify_node<br/>HITL interrupt & Command resume]
    clarify --> intake
    intake -->|needs_clarification = False| plan[plan_node<br/>Build validated 2-query SearchPlan]
    plan --> fetch[fetch_node<br/>Adzuna API + retries + cumulative dedupe]
    fetch -->|not fatal AND deduped < 15 AND retry_count < 2| broaden[broaden_node<br/>Relax seniority / window / region]
    broaden --> fetch
    fetch -->|fatal_error OR deduped >= 15 OR retry_count >= 2| analyze[analyze_node<br/>Deterministic salary, volume, skills & confidence]
    analyze --> brief[brief_node<br/>Validated MarketBrief JSON + Markdown]
    brief --> END
```

## Project Structure

```text
talent-market-scout-agent/
├── app.py                     # CLI runner (Rich output, HITL prompts, JSON/MD export)
├── requirements.txt           # Python dependencies
├── .env.example               # Placeholder environment variables
├── README.md
├── frontend/                  # Minimal web UI served by FastAPI
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/
│   ├── __init__.py
│   ├── config.py              # Dynamic environment & runtime configuration helpers
│   ├── state.py               # TypedDict AgentState + Pydantic v2 schemas
│   ├── prompts.py             # Role/schema/data-boundary LLM prompts & sanitization
│   ├── llm.py                 # ChatOpenAI setup, structured coercion, retry & fallback wiring
│   ├── adzuna.py              # Adzuna API client, tenacity retries, dedupe & @tool
│   ├── analytics.py           # Deterministic salary, volume, skills, FX & confidence math
│   ├── graph.py               # StateGraph wiring, InMemorySaver & InMemoryStore
│   ├── api.py                 # FastAPI + SSE server & static frontend mount
│   └── nodes/                 # Graph nodes grouped by responsibility
│       ├── __init__.py
│       ├── memory.py          # User preference lookup/save in LangGraph Store
│       ├── parse.py           # intake_node, clarify_node, validation & heuristic fallback
│       ├── plan.py            # plan_node, tool-call validation & deterministic planner
│       ├── search.py          # fetch_node & broaden_node
│       └── narrative.py       # reject_node, analyze_node, brief_node & numeric validator
├── tests/                     # Offline pytest suite (API calls stubbed via tests/conftest.py)
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_adzuna.py
│   ├── test_analytics.py
│   ├── test_graph.py
│   ├── test_prompts.py
│   └── test_web_app.py
└── samples/                   # Saved live sample runs (JSON + Markdown briefs)
```

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your API keys (`OPENAI_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and optional `ADZUNA_DEFAULT_COUNTRY`, `OPENAI_MODEL`, `OPENAI_FALLBACK_MODEL`). Never commit `.env`.

## Running

### CLI (`app.py`)

```powershell
# Run with query and print LangGraph trace
python app.py -q "Senior Backend Engineer in Bengaluru" --show-trace

# Persist user currency preference across runs and export brief files
python app.py -q "Data Engineer in Hyderabad" --user-id alice --currency USD --save-prefix out/data_hyd
```

### Web App (`src.api`)

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
# Or:
python -m src.api
```

Open <http://127.0.0.1:8000> in your browser. Key endpoints: `GET /health`, `GET /api/config`, `GET /api/preferences`, `PUT /api/preferences`, `POST /api/runs`, and `POST /api/runs/{thread_id}/resume`.

### Tests

All unit and integration tests run offline using `monkeypatch` stubs in `tests/conftest.py` (ignoring local `.env` credentials):

```powershell
pytest -v
```

## Known Limitations

- **Adzuna Snippet Truncation:** Live Adzuna search results truncate `description` to ~500 characters; skills mentioned later in full job descriptions are undercounted.
- **Curated Skill & Synonym Matching:** `SKILL_PATTERNS` and `ROLE_TOKEN_SYNONYMS` in `src/analytics.py` are fixed regex dictionaries; emerging tools or unusual role titles outside those lists are not extracted.
- **Predicted Salaries in Percentiles:** Main salary statistics (`min`, `p10`, `p25`, `median`, `p75`, `p90`, `max`, `iqr`) include both employer-reported and Adzuna-predicted salaries (`reported_median` separates employer-reported postings).
- **Coarse Location Deduplication:** When Adzuna returns a country-level `location.display_name` (such as `"India"`), distinct postings at the same `(title, company)` across cities collapse under the same dedupe fingerprint.
- **Broadening Metadata & State Map:** `broaden_node` replaces `state["search_plan"]` with the broadened query rather than appending all prior plans, `US_STATE_NAMES` expands only 9 US state codes, and `compute_confidence` does not apply a separate penalty for broadened scope.
- **Static FX Rates & In-Memory Persistence:** Currency conversions use hardcoded indicative `FX_RATES_PER_USD`, and LangGraph `InMemorySaver` / `InMemoryStore` reset when the process restarts.
- **Heuristic Fallback When OpenAI Key Is Absent:** Without a valid `OPENAI_API_KEY`, parsing, planning, and narrative synthesis fall back to deterministic rule-based helpers with narrower natural-language coverage than the LLM path.
