# Talent Market Scout Agent
 
Ask a hiring question in plain English, like "Senior Backend Engineer in Bengaluru", and get back a short market brief in JSON and Markdown. It's built with LangGraph, pulls live job postings from Adzuna, and does the number crunching in plain Python.
 
## How it works
 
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
 
A few choices shape how it behaves:
 
- **The LLM doesn't do the math.** Salaries, percentiles, recency, skill counts and confidence scores are all calculated in Python (`src/analytics.py`). The LLM (`src/prompts.py`, `src/llm.py`) only reads your query, plans the Adzuna searches and writes the narrative. The code then checks what it wrote against the computed numbers, and job posting text is treated as untrusted data.
- **It asks instead of guessing.** If your query is vague, too broad or missing a location, the graph pauses (LangGraph `interrupt()` in `clarify_node`) and picks up again once you answer (`Command(resume=...)`). If it still can't work out what you mean, or the question is off-topic, it stops cleanly in `reject_node`.
- **It widens the search when results are thin.** With fewer than 15 unique postings, it retries up to twice: first by dropping the seniority filter and looking back 90 days, then by expanding from the city to the state or country. Bad credentials (401/403) don't trigger retries.
- **It remembers your currency.** The preference is saved per `user_id` using LangGraph's `InMemoryStore`.
 
You can use it from the terminal (a Rich CLI in `app.py`) or in the browser (Streamlit in `streamlit_app.py`, or FastAPI with SSE in `src/api.py` and `frontend/`).
 
## Setup
 
1. Create a virtual environment and install the dependencies:
 
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
 
   pip install -r requirements.txt
   ```
 
2. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. You can also override `ADZUNA_DEFAULT_COUNTRY`, `OPENAI_MODEL`, `OPENAI_FALLBACK_MODEL` and `SCOUT_MAX_RESULTS_PER_QUERY`. Please don't commit `.env`.
 
## Running it
 
**From the terminal:**
 
```powershell
python app.py -q "Senior Backend Engineer in Bengaluru" --show-trace
python app.py -q "Data Engineer in Hyderabad" --user-id alice --currency USD --save-prefix out/data_hyd
```
 
**In the browser (Streamlit):**

```powershell
streamlit run streamlit_app.py
```

**In the browser (FastAPI + SSE):**
 
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
# Then open http://127.0.0.1:8000
```
 
**Tests** run offline, with the APIs stubbed in `tests/conftest.py`:
 
```powershell
pytest -v
```
 
## Where it falls short
 
- **Skills get undercounted.** Adzuna cuts descriptions off at about 500 characters, so anything listed further down a posting is missed.
- **Some salaries are estimates.** The main bands (`p10` to `p90`, `median`, `iqr`) mix employer-reported pay with Adzuna's predictions. Check `reported_median` if you only want reported figures.
- **The skill list is fixed.** `SKILL_PATTERNS` and `ROLE_TOKEN_SYNONYMS` in `src/analytics.py` are hand-written regexes, so technologies not on the list won't show up.
- **Deduping by location is rough.** When Adzuna only says something like "India", separate openings in different cities with the same title and company can get merged.
- **Broadening has quirks.** Each retry replaces the earlier search plan instead of adding to it. Outside the US, a single-word city name jumps straight to a country-wide search on the second retry. The confidence score also doesn't penalise broadened searches separately.
- **Nothing survives a restart, and FX rates are static.** `InMemorySaver` and `InMemoryStore` live in memory, and currency conversion uses hardcoded, approximate rates (`FX_RATES_PER_USD`).
- **It works without OpenAI, but less well.** With no valid `OPENAI_API_KEY`, simple rules handle parsing, planning and the write-up, and they understand fewer ways of phrasing a query.
 