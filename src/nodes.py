"""LangGraph node implementations: intake, clarify, plan, fetch, analyze, brief."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.types import interrupt

from src.analytics import run_market_analytics
from src.state import (
    AgentState,
    MarketAnalytics,
    MarketBrief,
    ParsedQuery,
    SearchPlan,
    SearchQuerySpec,
)
from src.tools import (
    COUNTRY_ALIASES,
    COUNTRY_CURRENCY,
    dedupe_jobs,
    fetch_adzuna_jobs,
    normalize_country_code,
)

GENERIC_ROLE_WORDS = {
    "job",
    "jobs",
    "role",
    "roles",
    "work",
    "career",
    "careers",
    "hiring",
    "position",
    "positions",
    "opening",
    "openings",
    "tech",
    "market",
    "salary",
    "salaries",
    "anything",
}

ROLE_STOPWORDS = {
    "in",
    "for",
    "at",
    "the",
    "a",
    "an",
    "of",
    "on",
    "with",
    "to",
    "and",
    "or",
    "me",
    "find",
    "scout",
    "check",
    "show",
    "get",
    "please",
    "from",
    "user",
    "clarification",
}

US_LOCATION_HINTS = {
    "austin",
    "new york",
    "nyc",
    "san francisco",
    "seattle",
    "boston",
    "chicago",
    "los angeles",
    "denver",
    "atlanta",
    "miami",
    "dallas",
    "tx",
    "ca",
    "ny",
    "wa",
    "ma",
    "usa",
    "us",
}

UK_LOCATION_HINTS = {"london", "manchester", "bristol", "cambridge", "edinburgh", "uk"}
CA_LOCATION_HINTS = {"toronto", "vancouver", "montreal", "ottawa", "canada"}
DE_LOCATION_HINTS = {"berlin", "munich", "hamburg", "frankfurt", "germany"}
IN_LOCATION_HINTS = {"bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "delhi", "india"}


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or "placeholder" in lowered


def _get_llm(mock_mode: bool = False) -> ChatOpenAI | None:
    """Return configured ChatOpenAI client unless mock_mode is active or key is absent."""
    if mock_mode:
        return None
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if _is_placeholder(api_key):
        return None
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    return ChatOpenAI(model=model, temperature=0.1)


def _infer_country_from_text(text: str, default_country: str = "us") -> str:
    lowered = text.lower()
    for alias, code in COUNTRY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return code
    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in UK_LOCATION_HINTS):
        return "gb"
    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in CA_LOCATION_HINTS):
        return "ca"
    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in DE_LOCATION_HINTS):
        return "de"
    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in IN_LOCATION_HINTS):
        return "in"
    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in US_LOCATION_HINTS):
        return "us"
    return normalize_country_code(default_country, default="us")


def _heuristic_parse_query(text: str, default_country: str = "us") -> ParsedQuery:
    """Deterministic fallback parser when running without an LLM key or in mock mode."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    lowered = cleaned.lower()

    country = _infer_country_from_text(cleaned, default_country=default_country)
    remote_only = bool(re.search(r"\bremote\b|\bwfh\b", lowered))

    seniority: Any = "unspecified"
    for level in ("executive", "staff", "lead", "senior", "mid", "entry"):
        if re.search(rf"\b{level}\b", lowered):
            seniority = level
            break

    employment_type: Any = "unspecified"
    if re.search(r"\bcontract(?:or)?\b", lowered):
        employment_type = "contract"
    elif re.search(r"\bpart[\s-]time\b", lowered):
        employment_type = "part_time"
    elif re.search(r"\bpermanent\b", lowered):
        employment_type = "permanent"
    elif re.search(r"\bfull[\s-]time\b", lowered):
        employment_type = "full_time"

    # Extract "in <Location>" pattern
    location: str | None = None
    loc_match = re.search(
        r"\bin\s+([A-Za-z][A-Za-z\s.,-]{1,40}?)(?:\s+(?:with|for|remote|full|part|contract|over|under)\b|$)",
        cleaned,
        re.IGNORECASE,
    )
    role_part = cleaned
    if loc_match:
        candidate_loc = loc_match.group(1).strip(" ,.")
        if candidate_loc.lower() not in {"tech", "ai", "ml", "data", "software", "finance"}:
            location = candidate_loc
            role_part = (cleaned[: loc_match.start()] + " " + cleaned[loc_match.end() :]).strip()

    # Strip boilerplate command phrases from role_part
    role_part = re.sub(
        r"^(?:please\s+)?(?:scout|research|find|search|analyze|check|look up|get|show)\s+(?:the\s+)?(?:market\s+for\s+|for\s+)?",
        "",
        role_part,
        flags=re.IGNORECASE,
    ).strip()
    role_part = re.sub(r"\bremote\b", "", role_part, flags=re.IGNORECASE).strip(" ,.-")
    role_part = re.sub(r"\s+", " ", role_part).strip()

    # Detect keywords in "with X, Y" or skills mentioned
    keywords: list[str] = []
    for kw in ("PyTorch", "Python", "LangGraph", "LLM", "Kubernetes", "AWS", "React", "TypeScript", "SQL"):
        if re.search(rf"\b{re.escape(kw)}\b", cleaned, re.IGNORECASE):
            keywords.append(kw)

    ambiguities: list[str] = []
    role_tokens = [tok.lower() for tok in re.findall(r"[a-zA-Z0-9+#-]+", role_part)]
    non_generic = [
        tok for tok in role_tokens if tok not in GENERIC_ROLE_WORDS and tok not in ROLE_STOPWORDS
    ]
    if not role_part or not non_generic:
        ambiguities.append("Target job title or functional role is missing or too generic.")
        role_part = ""

    default_results = int(os.getenv("SCOUT_MAX_RESULTS_PER_QUERY", "25") or "25")
    return ParsedQuery(
        role=role_part,
        keywords=keywords,
        location=location,
        country=country,
        remote_only=remote_only,
        seniority=seniority,
        employment_type=employment_type,
        max_days_old=30,
        results_per_query=max(5, min(50, default_results)),
        ambiguity_reasons=ambiguities,
    )


def _needs_clarification(parsed: ParsedQuery, attempts: int) -> bool:
    if attempts >= 1:
        return False
    role_clean = parsed.role.strip()
    if not role_clean:
        return True
    role_tokens = [tok.lower() for tok in re.findall(r"[a-zA-Z0-9+#-]+", role_clean)]
    meaningful = [
        tok for tok in role_tokens if tok not in GENERIC_ROLE_WORDS and tok not in ROLE_STOPWORDS
    ]
    if not meaningful:
        return True
    if any("missing" in reason.lower() or "generic" in reason.lower() for reason in parsed.ambiguity_reasons):
        return True
    return False


def intake_node(state: AgentState) -> dict[str, Any]:
    """Parse raw user query (+ any clarification) into ParsedQuery and detect ambiguities."""
    raw_query = (state.get("raw_query") or "").strip()
    user_clarification = (state.get("user_clarification") or "").strip()
    attempts = int(state.get("clarification_attempts") or 0)
    mock_mode = bool(state.get("mock_mode", False))
    default_country = normalize_country_code(os.getenv("ADZUNA_DEFAULT_COUNTRY", "us"))

    combined_query = raw_query
    if user_clarification:
        combined_query = f"{raw_query}\nClarification from user: {user_clarification}".strip()

    llm = _get_llm(mock_mode=mock_mode)
    if llm is not None:
        structured_llm = llm.with_structured_output(ParsedQuery)
        system_prompt = (
            "You are a talent market research intake parser. Extract structured job search parameters "
            "from the user's request.\n"
            "- Set `role` to the target job title/discipline (leave empty string if missing or purely generic like 'jobs').\n"
            "- Set `country` to a 2-letter Adzuna code (us, gb, ca, au, de, fr, in, nl, sg, etc.), defaulting to "
            f"'{default_country}' unless a city/country clearly indicates another country.\n"
            "- Add items to `ambiguity_reasons` ONLY when the request lacks a clear target role/title or is too vague "
            "to run a meaningful job market search. Do NOT flag missing city as ambiguous if a country is implied."
        )
        try:
            parsed: ParsedQuery = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=combined_query),
                ]
            )
            parsed.country = normalize_country_code(parsed.country, default=default_country)
        except Exception:
            heuristic_input = user_clarification or combined_query
            parsed = _heuristic_parse_query(heuristic_input, default_country=default_country)
    else:
        # In heuristic mode, if user provided clarification, parse it directly when it contains a role
        if user_clarification:
            clar_parsed = _heuristic_parse_query(user_clarification, default_country=default_country)
            if clar_parsed.role:
                parsed = clar_parsed
            else:
                parsed = _heuristic_parse_query(raw_query, default_country=default_country)
        else:
            parsed = _heuristic_parse_query(combined_query, default_country=default_country)

    # If clarification already occurred and role is still empty, fall back to combined text cleanly.
    if attempts >= 1 and not parsed.role.strip():
        fallback = user_clarification or raw_query or "Software Engineer"
        parsed.role = fallback[:80].strip()
        parsed.ambiguity_reasons = []

    ask_clarification = _needs_clarification(parsed, attempts=attempts)
    trace_msg = (
        f"intake: role='{parsed.role}', location='{parsed.location}', "
        f"country='{parsed.country}', needs_clarification={ask_clarification}"
    )

    updates: dict[str, Any] = {
        "parsed_query": parsed.model_dump(),
        "needs_clarification": ask_clarification,
        "trace": [trace_msg],
    }
    if not state.get("messages") and raw_query:
        updates["messages"] = [HumanMessage(content=raw_query)]
    return updates


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to ask the user for missing search details."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    attempts = int(state.get("clarification_attempts") or 0)
    reasons = parsed.ambiguity_reasons or ["Target job title or specialization is missing."]

    question = (
        "Could you clarify the target job title or discipline you want to benchmark "
        "(and optionally city/country or remote preference)? "
        f"[Reason: {'; '.join(reasons)}]"
    )

    answer = interrupt(
        {
            "question": question,
            "ambiguity_reasons": reasons,
        }
    )
    answer_text = str(answer).strip() if answer is not None else ""

    return {
        "clarifying_question": question,
        "user_clarification": answer_text,
        "clarification_attempts": attempts + 1,
        "needs_clarification": False,
        "messages": [
            AIMessage(content=question),
            HumanMessage(content=answer_text),
        ],
        "trace": [f"clarify: received='{answer_text}'"],
    }


def _build_deterministic_plan(parsed: ParsedQuery) -> SearchPlan:
    role_what = parsed.role.strip() or "Software Engineer"
    if parsed.keywords:
        top_kws = [kw for kw in parsed.keywords if kw.lower() not in role_what.lower()][:2]
        primary_what = f"{role_what} {' '.join(top_kws)}".strip()
    else:
        primary_what = role_what

    full_time_flag = True if parsed.employment_type == "full_time" else None
    permanent_flag = True if parsed.employment_type == "permanent" else None
    contract_flag = True if parsed.employment_type == "contract" else None

    queries: list[SearchQuerySpec] = [
        SearchQuerySpec(
            label="primary_exact",
            country=parsed.country,
            what=primary_what,
            where=parsed.location,
            results_per_page=parsed.results_per_query,
            max_days_old=parsed.max_days_old,
            full_time=full_time_flag,
            permanent=permanent_flag,
            contract=contract_flag,
            page=1,
        )
    ]

    # Add a complementary query variant for broader market signal
    if parsed.remote_only:
        queries.append(
            SearchQuerySpec(
                label="remote_variant",
                country=parsed.country,
                what=f"{role_what} remote",
                where=parsed.location,
                results_per_page=parsed.results_per_query,
                max_days_old=parsed.max_days_old,
                page=1,
            )
        )
    elif parsed.location:
        queries.append(
            SearchQuerySpec(
                label="national_benchmark",
                country=parsed.country,
                what=role_what,
                where=None,
                results_per_page=min(20, parsed.results_per_query),
                max_days_old=parsed.max_days_old,
                page=1,
            )
        )
    else:
        queries.append(
            SearchQuerySpec(
                label="primary_page_2",
                country=parsed.country,
                what=role_what,
                where=None,
                results_per_page=parsed.results_per_query,
                max_days_old=parsed.max_days_old,
                page=2,
            )
        )

    return SearchPlan(
        rationale=(
            f"Run primary search for '{primary_what}' in country='{parsed.country}'"
            + (f" (where='{parsed.location}')" if parsed.location else "")
            + " plus a secondary comparison/depth query."
        ),
        queries=queries,
    )


def plan_node(state: AgentState) -> dict[str, Any]:
    """Generate a targeted 1-3 query Adzuna SearchPlan."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    mock_mode = bool(state.get("mock_mode", False))
    llm = _get_llm(mock_mode=mock_mode)

    if llm is not None:
        structured_llm = llm.with_structured_output(SearchPlan)
        prompt = (
            "Design a concise 2-query Adzuna job search plan (max 3 queries) for the parsed request. "
            "Query 1 should closely match the requested role, keywords, and location. "
            "Query 2 should capture either an adjacent/synonym role title, page 2 for depth, or a broader/remote benchmark. "
            f"Country must remain '{parsed.country}'. Keep results_per_page <= {parsed.results_per_query}."
        )
        try:
            plan: SearchPlan = structured_llm.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=parsed.model_dump_json(indent=2)),
                ]
            )
            for q in plan.queries:
                q.country = normalize_country_code(q.country, default=parsed.country)
                q.results_per_page = max(5, min(50, q.results_per_page))
        except Exception:
            plan = _build_deterministic_plan(parsed)
    else:
        plan = _build_deterministic_plan(parsed)

    return {
        "search_plan": plan.model_dump(),
        "trace": [f"plan: {len(plan.queries)} queries ({[q.label for q in plan.queries]})"],
    }


def fetch_node(state: AgentState) -> dict[str, Any]:
    """Execute planned Adzuna queries with retry, normalization, and deduplication."""
    plan = SearchPlan.model_validate(state.get("search_plan") or {})
    mock_mode = bool(state.get("mock_mode", False))

    raw_jobs: list[dict[str, Any]] = []
    fetch_errors: list[str] = []
    max_api_count = 0

    for spec in plan.queries:
        try:
            result = fetch_adzuna_jobs(
                what=spec.what,
                where=spec.where,
                country=spec.country,
                results_per_page=spec.results_per_page,
                max_days_old=spec.max_days_old,
                page=spec.page,
                full_time=spec.full_time,
                permanent=spec.permanent,
                contract=spec.contract,
                source_query=spec.label,
                mock_mode=mock_mode,
            )
            max_api_count = max(max_api_count, int(result.get("count") or 0))
            raw_jobs.extend(result.get("jobs") or [])
        except Exception as exc:
            fetch_errors.append(f"[{spec.label}] {exc}")

    deduped = dedupe_jobs(raw_jobs)
    deduped_dicts = [job.model_dump() for job in deduped]

    return {
        "raw_jobs": raw_jobs,
        "deduped_jobs": deduped_dicts,
        "total_market_count": max_api_count,
        "fetch_errors": fetch_errors,
        "trace": [
            f"fetch: raw={len(raw_jobs)}, deduped={len(deduped_dicts)}, "
            f"api_count={max_api_count}, errors={len(fetch_errors)}"
        ],
    }


def analyze_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic Python analytics over deduplicated postings."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    deduped_jobs = state.get("deduped_jobs") or []
    raw_jobs = state.get("raw_jobs") or []
    total_market_count = int(state.get("total_market_count") or 0)
    fetch_errors = state.get("fetch_errors") or []

    analytics = run_market_analytics(
        jobs=deduped_jobs,
        total_api_count=total_market_count,
        fetched_count=len(raw_jobs),
        country=parsed.country,
        fetch_errors=fetch_errors,
    )

    return {
        "analytics": analytics.model_dump(),
        "trace": [
            f"analyze: median={analytics.salary.median} {analytics.salary.currency}, "
            f"confidence={analytics.confidence.score} ({analytics.confidence.level})"
        ],
    }


def _fmt_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    symbol_map = {
        "USD": "$",
        "GBP": "£",
        "EUR": "€",
        "CAD": "CA$",
        "AUD": "A$",
        "INR": "₹",
    }
    sym = symbol_map.get(currency, f"{currency} ")
    return f"{sym}{amount:,.0f}"


def _build_deterministic_brief(
    parsed: ParsedQuery,
    analytics: MarketAnalytics,
    fetch_errors: list[str],
) -> MarketBrief:
    """Create a grounded MarketBrief directly from deterministic analytics."""
    sal = analytics.salary
    vol = analytics.volume
    conf = analytics.confidence
    loc_label = parsed.location or parsed.country.upper()

    headline = f"Talent Market Brief: {parsed.role or 'Target Role'} ({loc_label})"

    if vol.deduped_count == 0:
        exec_summary = (
            f"No active postings matched '{parsed.role}' in {loc_label} across the executed queries. "
            "Confidence is low; broaden role keywords, remove location filters, or verify API configuration."
        )
    else:
        median_str = _fmt_money(sal.median, sal.currency)
        exec_summary = (
            f"Analyzed {vol.deduped_count} unique active postings (from {vol.fetched_count} fetched; "
            f"{vol.total_api_count:,} total market listings reported by Adzuna) for {parsed.role} in {loc_label}. "
            f"Median midpoint compensation is {median_str} ({sal.currency}) across {sal.total_with_salary} "
            f"salary-disclosed roles ({sal.coverage_ratio:.0%} coverage), with {vol.remote_share:.0%} remote share "
            f"and {conf.level.upper()} data confidence ({conf.score:.2f}/1.00)."
        )

    comp_insights: list[str] = []
    if sal.total_with_salary > 0:
        comp_insights.append(
            f"Band spread: P25 {_fmt_money(sal.p25, sal.currency)} | "
            f"Median {_fmt_money(sal.median, sal.currency)} | "
            f"P75 {_fmt_money(sal.p75, sal.currency)} (IQR: {_fmt_money(sal.iqr, sal.currency)})."
        )
        comp_insights.append(
            f"Full range spans {_fmt_money(sal.min, sal.currency)} to {_fmt_money(sal.max, sal.currency)} "
            f"(Mean: {_fmt_money(sal.mean, sal.currency)})."
        )
        comp_insights.append(
            f"Disclosure mix: {sal.reported_count} employer-reported vs {sal.predicted_count} Adzuna-predicted "
            f"({sal.missing_count} postings omitted salary)."
            + (
                f" Reported-only median: {_fmt_money(sal.reported_median, sal.currency)}."
                if sal.reported_median is not None
                else ""
            )
        )
    else:
        comp_insights.append("No numeric salary ranges were disclosed in the retrieved postings.")

    demand_signals = [
        f"Total market depth: {vol.total_api_count:,} active listings reported; {vol.deduped_count} unique postings analyzed after removing {vol.duplicate_count} duplicate(s) ({vol.duplicate_rate:.0%} overlap).",
        f"Work mode: {vol.remote_count} remote-tagged postings ({vol.remote_share:.0%} of sample).",
        f"Freshness: {vol.recency_7d} posted within 7 days, {vol.recency_14d} within 8-14 days, {vol.recency_30d_plus} older than 14 days.",
    ]

    top_skills_str = ", ".join(f"{s.name} ({s.count})" for s in vol.top_skills[:6]) or "None extracted"
    top_companies_str = ", ".join(f"{c.name} ({c.count})" for c in vol.top_companies[:5]) or "None identified"
    top_locs_str = ", ".join(f"{l.name} ({l.count})" for l in vol.top_locations[:5]) or "Unspecified"
    landscape = [
        f"Top requested skills: {top_skills_str}.",
        f"Active hiring organizations in sample: {top_companies_str}.",
        f"Primary locations in sample: {top_locs_str}.",
    ]

    caveats = list(conf.warnings) if conf.warnings else [
        f"Sample passes quality checks with {conf.level} confidence ({conf.score:.2f}/1.00)."
    ]
    if fetch_errors:
        caveats.extend(fetch_errors)

    actions = [
        "Anchor target compensation offers near the P50-P75 range for competitive senior/specialized candidates."
        if sal.median is not None
        else "Collect direct comp benchmarks via recruiter screen since public salary disclosure is sparse.",
        f"Prioritize screening for high-frequency skills ({', '.join(s.name for s in vol.top_skills[:3])})."
        if vol.top_skills
        else "Refine role keywords to capture clearer technical skill requirements.",
        "Include remote or hybrid flexibility in job specs to stay competitive."
        if vol.remote_share >= 0.25
        else "Highlight on-site/hybrid perks, as the sampled market skews predominantly location-bound.",
    ]

    return MarketBrief(
        headline=headline,
        executive_summary=exec_summary,
        compensation_insights=comp_insights,
        demand_and_hiring_signals=demand_signals,
        skill_and_employer_landscape=landscape,
        caveats_and_confidence=caveats,
        recommended_actions=actions,
    )


def render_brief_markdown(
    parsed: ParsedQuery,
    analytics: MarketAnalytics,
    brief: MarketBrief,
    mock_mode: bool,
    fetch_errors: list[str],
) -> str:
    """Render deterministic analytics and synthesized brief into clean Markdown."""
    sal = analytics.salary
    vol = analytics.volume
    conf = analytics.confidence
    cur = sal.currency

    lines: list[str] = [
        f"# {brief.headline}",
        "",
        f"> **Data Mode:** `{'mock' if mock_mode else 'live-adzuna'}` | "
        f"**Country:** `{parsed.country.upper()}` | "
        f"**Location Filter:** `{parsed.location or 'Country-wide'}` | "
        f"**Confidence:** `{conf.level.upper()} ({conf.score:.2f}/1.00)`",
        "",
        "## Executive Summary",
        brief.executive_summary,
        "",
        "## Market KPIs (Deterministic)",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Market Listings (Adzuna) | {vol.total_api_count:,} |",
        f"| Fetched Postings | {vol.fetched_count} |",
        f"| Deduplicated Postings Analyzed | {vol.deduped_count} |",
        f"| Remote Share | {vol.remote_share:.1%} ({vol.remote_count}/{vol.deduped_count}) |",
        f"| Salary Coverage | {sal.coverage_ratio:.1%} ({sal.total_with_salary}/{vol.deduped_count}) |",
        f"| Reported vs. Predicted Salaries | {sal.reported_count} reported / {sal.predicted_count} predicted |",
        f"| Median Midpoint Salary | {_fmt_money(sal.median, cur)} |",
        f"| P25 – P75 Range (IQR) | {_fmt_money(sal.p25, cur)} – {_fmt_money(sal.p75, cur)} ({_fmt_money(sal.iqr, cur)}) |",
        f"| P10 / P90 | {_fmt_money(sal.p10, cur)} / {_fmt_money(sal.p90, cur)} |",
        "",
        "## Compensation Insights",
    ]
    lines.extend(f"- {item}" for item in brief.compensation_insights)
    lines.extend(["", "## Demand & Hiring Signals"])
    lines.extend(f"- {item}" for item in brief.demand_and_hiring_signals)
    lines.extend(["", "## Skill & Employer Landscape"])
    lines.extend(f"- {item}" for item in brief.skill_and_employer_landscape)

    if vol.top_skills:
        lines.extend(
            [
                "",
                "### Top Extracted Skills",
                "| Skill | Mentions | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for skill in vol.top_skills[:8]:
            lines.append(f"| {skill.name} | {skill.count} | {skill.share:.1%} |")

    lines.extend(["", "## Caveats & Data Confidence"])
    lines.extend(f"- {item}" for item in brief.caveats_and_confidence)
    if fetch_errors:
        lines.extend(["", "### Fetch Errors"])
        lines.extend(f"- `{err}`" for err in fetch_errors)

    lines.extend(["", "## Recommended Actions"])
    lines.extend(f"- {item}" for item in brief.recommended_actions)

    if analytics.sample_postings:
        lines.extend(["", "## Sample Cited Postings"])
        for post in analytics.sample_postings:
            s_min = _fmt_money(post.get("salary_min"), cur)
            s_max = _fmt_money(post.get("salary_max"), cur)
            comp_str = f"{s_min}–{s_max}" if post.get("salary_min") or post.get("salary_max") else "Not disclosed"
            pred_tag = " (predicted)" if post.get("salary_is_predicted") else ""
            url = post.get("redirect_url") or ""
            title = post.get("title") or "Role"
            title_md = f"[{title}]({url})" if url else title
            lines.append(
                f"- **{title_md}** — {post.get('company')} ({post.get('location')}) | Salary: {comp_str}{pred_tag}"
            )

    lines.append("")
    return "\n".join(lines)


def brief_node(state: AgentState) -> dict[str, Any]:
    """Synthesize final structured JSON and Markdown Talent Market Brief."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    analytics = MarketAnalytics.model_validate(state.get("analytics") or {})
    fetch_errors = state.get("fetch_errors") or []
    mock_mode = bool(state.get("mock_mode", False))

    llm = _get_llm(mock_mode=mock_mode)
    if llm is not None and analytics.volume.deduped_count > 0:
        structured_llm = llm.with_structured_output(MarketBrief)
        system_prompt = (
            "You are a Talent Market Intelligence Analyst writing an executive brief. "
            "CRITICAL RULE: Never invent, estimate, or alter any numbers, percentages, counts, or salaries. "
            "Use ONLY the exact metrics provided in the JSON analytics payload. "
            "Clearly mention any confidence warnings or predicted-salary caveats."
        )
        user_payload = json.dumps(
            {
                "parsed_query": parsed.model_dump(),
                "analytics": analytics.model_dump(),
                "fetch_errors": fetch_errors,
            },
            indent=2,
        )
        try:
            brief_obj: MarketBrief = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_payload),
                ]
            )
        except Exception:
            brief_obj = _build_deterministic_brief(parsed, analytics, fetch_errors)
    else:
        brief_obj = _build_deterministic_brief(parsed, analytics, fetch_errors)

    brief_markdown = render_brief_markdown(
        parsed=parsed,
        analytics=analytics,
        brief=brief_obj,
        mock_mode=mock_mode,
        fetch_errors=fetch_errors,
    )

    brief_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "mock" if mock_mode else "live",
        "raw_query": state.get("raw_query") or "",
        "user_clarification": state.get("user_clarification"),
        "parsed_query": parsed.model_dump(),
        "search_plan": state.get("search_plan"),
        "analytics": analytics.model_dump(),
        "brief": brief_obj.model_dump(),
        "fetch_errors": fetch_errors,
    }

    return {
        "brief_structured": brief_obj.model_dump(),
        "brief_markdown": brief_markdown,
        "brief_json": brief_json,
        "messages": [AIMessage(content=brief_markdown)],
        "trace": ["brief: synthesized JSON and Markdown report"],
    }
