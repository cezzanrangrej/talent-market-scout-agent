# Talent Market Scout Agent

A LangGraph-powered Talent Market Intelligence Agent that turns natural-language hiring queries into **verifiable, structured market briefs** (JSON + Markdown) backed by live Adzuna job postings and deterministic Python analytics.

## Key Engineering Choices

- **Hybrid Deterministic + LLM Architecture:** All numerical metrics (median, P10/P25/P75/P90, IQR, employer pay disclosure rate, recency buckets, deduplication rate, and confidence score) are computed deterministically in Python (`src/analytics.py`). The LLM (`src/nodes.py`) is strictly scoped to query parsing, search planning, and grounded narrative synthesis via Pydantic `with_structured_output()`.
- **Human-in-the-Loop (HITL) Clarification:** Ambiguous or overly broad requests (e.g., `"Engineer in India"`) pause cleanly via LangGraph `interrupt()` backed by `InMemorySaver` and resume with `Command(resume=...)`—with zero LLM calls inside the interrupt node to keep resumes idempotent.
- **Bounded Search-Broadening Loop:** If initial deduplicated postings fall below the minimum threshold (`< 15`), a conditional edge routes through `broaden_node` (Step 1: relax seniority prefix + expand lookback to 90 days locally; Step 2: widen city to parent state/country) and caps strictly at **2 retries** to guarantee termination.
- **Resilient Tooling & Offline Mode:** Adzuna requests use exponential backoff on HTTP 429/5xx and timeouts, fail fast on 401/403, deduplicate by ID and normalized `(title, company)` preferring employer-reported salaries, and support full `--mock` execution for deterministic CI testing.

## Architecture (LangGraph `StateGraph`)

```mermaid
flowchart TD
    START([START]) --> intake[intake_node<br/>Parse query & detect ambiguity]
    intake -->|needs_clarification = True| clarify[clarify_node<br/>HITL interrupt & Command resume]
    clarify --> intake
    intake -->|needs_clarification = False| plan[plan_node<br/>Build paginated SearchPlan]
    plan --> fetch[fetch_node<br/>Adzuna API + retries + cumulative dedupe]
    fetch -->|deduped < 15 AND retry_count < 2| broaden[broaden_node<br/>Relax seniority / window / region]
    broaden --> fetch
    fetch -->|deduped >= 15 OR retry_count >= 2| analyze[analyze_node<br/>Deterministic salary, volume, skills & confidence]
    analyze --> brief[brief_node<br/>Structured MarketBrief JSON + Markdown]
    brief --> END([END])