# Talent Market Scout Agent

A LangGraph-powered Talent Market Intelligence agent that converts natural-language hiring questions into grounded compensation, demand, skill, and confidence briefs using live Adzuna job posting data and deterministic Python analytics.

## Architecture

```text
START -> intake --(ambiguous)--> clarify (LangGraph interrupt) --> intake
           |
       (clear)
           v
          plan -> fetch (Adzuna + retry/dedupe) -> analyze (deterministic math) -> brief -> END
```

- **State & Schemas (`src/state.py`)**: `AgentState` (`TypedDict` with `add_messages` and trace reducers) paired with Pydantic v2 models (`ParsedQuery`, `SearchPlan`, `JobPosting`, `MarketAnalytics`, `MarketBrief`).
- **Tools (`src/tools.py`)**: `search_adzuna_jobs` LangChain `@tool`, `tenacity` exponential backoff on transient HTTP 429/5xx/network failures, fail-fast on 401/403 auth errors, posting normalization, cross-query deduplication, and deterministic `--mock` fixtures.
- **Deterministic Analytics (`src/analytics.py`)**: All compensation percentiles (`min`, `p10`, `p25`, `median`, `mean`, `p75`, `p90`, `max`, `iqr`), reported vs. predicted salary split, hiring volume, remote share, recency buckets, skill frequency extraction, and `0.0–1.0` confidence scoring are computed purely in Python—never estimated by an LLM.
- **Graph Nodes & Wiring (`src/nodes.py`, `src/graph.py`)**: Six-node `StateGraph` (`intake`, `clarify`, `plan`, `fetch`, `analyze`, `brief`) compiled with `InMemorySaver` to support `interrupt()` / `Command(resume=...)` human-in-the-loop clarification.
- **CLI Runner (`app.py`)**: Rich terminal runner supporting interactive prompts, `--query`, `--mock`, `--save-prefix`, and `--show-trace`.

## Project Structure

```text
talent-market-scout-agent/
├── src/
│   ├── __init__.py
│   ├── state.py          # TypedDict AgentState + Pydantic schemas
│   ├── tools.py          # Adzuna @tool + retry/dedupe helpers
│   ├── analytics.py      # Deterministic Python math (salary, volume, confidence)
│   ├── nodes.py          # Graph nodes (intake, clarify, plan, fetch, analyze, brief)
│   └── graph.py          # StateGraph wiring + InMemorySaver
├── tests/                # Pytest unit tests for math, tools, & graph edge cases
├── samples/              # Sample runs (JSON + Markdown)
├── app.py                # CLI runner
├── .env                  # Real API keys (gitignored)
├── .env.example          # Placeholder keys for reviewers
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

1. **Create/activate the virtual environment and install dependencies:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure API keys in `.env`:**

   Copy `.env.example` to `.env` (already scaffolded and listed in `.gitignore`) and fill in your credentials:

   ```ini
   OPENAI_API_KEY=sk-...
   OPENAI_MODEL=gpt-4o-mini
   ADZUNA_APP_ID=...
   ADZUNA_APP_KEY=...
   ADZUNA_DEFAULT_COUNTRY=us
   ```

   > **Security note:** `.env` is ignored via `.gitignore`. Never commit real API keys.

## Usage

### Run in Offline Mock Mode (no API keys required)

```powershell
.\.venv\Scripts\python.exe app.py --mock --query "Senior Machine Learning Engineer in Austin, TX" --show-trace
```

### Run Live (Adzuna + OpenAI) and Save JSON + Markdown Outputs

```powershell
.\.venv\Scripts\python.exe app.py --query "Senior Machine Learning Engineer in Austin, TX" --save-prefix "samples/sample_1_ml_engineer_us"
.\.venv\Scripts\python.exe app.py --query "Remote Product Manager in London, UK" --save-prefix "samples/sample_2_product_manager_uk"
```

### Interactive Clarification Demo

If a query lacks a clear target role (for example, `"jobs in Austin"`), the graph pauses at the `clarify` node via LangGraph `interrupt()` and prompts you in the terminal before resuming execution.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
