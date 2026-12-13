"""LLM system prompts and message builders for query parsing, search planning, and narrative synthesis."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.state import MarketAnalytics, ParsedQuery


def build_parse_system_prompt(default_country: str) -> str:
    """Return the system prompt for intake query parsing."""
    return (
        "You are a talent market research intake parser. Extract structured job search parameters "
        "from the user's request.\n"
        "- Set `is_job_query` to False and fill `off_topic_reason` when the latest message/request is greeting, "
        "small talk, personal questions (e.g., 'how are you?', 'tell me about you?'), general Q&A, coding help, "
        "preference-only commands ('set currency to USD'), or unrelated to job-market benchmarking. "
        "Set `is_job_query` to True for any hiring, job title, salary, skill, or talent market query—even if vague like 'jobs' or 'Engineer'.\n"
        "- Set `role` to the target job title/discipline (leave empty string if missing, off-topic, or purely generic like 'jobs').\n"
        "- Set `country` to a 2-letter Adzuna code (us, gb, ca, au, de, fr, in, nl, sg, etc.), defaulting to "
        f"'{default_country}' unless a city/country clearly indicates another country.\n"
        "- Set `requested_currency` to a 3-letter ISO currency code (e.g. 'USD', 'INR', 'GBP', 'EUR') ONLY if the user "
        "explicitly mentions or prefers a display currency; otherwise null.\n"
        "- Set `remember_preference` to True if the user states a currency or persistent preference.\n"
        "- Set `results_per_query` to 50 to collect a representative sample.\n"
        "- Add items to `ambiguity_reasons` when `is_job_query` is True and the request lacks a clear target "
        "role/title OR uses an overly broad single-word title without specialization (e.g., 'Engineer', 'Developers', 'Manager', 'Analyst'). "
        "Do NOT flag missing city as ambiguous if a country is implied."
    )


def build_parse_messages(combined_query: str, default_country: str) -> list[SystemMessage | HumanMessage]:
    """Build chat messages for the intake query parser."""
    return [
        SystemMessage(content=build_parse_system_prompt(default_country)),
        HumanMessage(content=combined_query),
    ]


def build_plan_system_prompt(country: str) -> str:
    """Return the system prompt for Adzuna search tool-call planning."""
    return (
        "You are planning job-market queries using the `search_adzuna_jobs` tool. "
        "Emit 2 `search_adzuna_jobs` tool calls for the parsed request: "
        "Call 1 should closely match the requested role, keywords, and location (page=1). "
        "Call 2 should fetch page=2 for depth OR a closely related role synonym in the SAME location. "
        "CRITICAL: If `location` is specified, keep `where` set to that exact location on EVERY tool call "
        "so out-of-region postings do not contaminate local compensation metrics. "
        f"Country must remain '{country}'. Set results_per_page=50 on every call."
    )


def build_plan_messages(parsed: ParsedQuery) -> list[SystemMessage | HumanMessage]:
    """Build chat messages for Adzuna search planning."""
    return [
        SystemMessage(content=build_plan_system_prompt(parsed.country)),
        HumanMessage(content=parsed.model_dump_json(indent=2)),
    ]


def build_narrative_system_prompt() -> str:
    """Return the system prompt for grounded MarketBrief narrative synthesis."""
    return (
        "You are a Talent Market Intelligence Analyst writing an executive brief. "
        "CRITICAL RULE: Never invent, estimate, or alter any numbers, percentages, counts, or salaries. "
        "Use ONLY the exact metrics provided in the JSON analytics payload. "
        "If `salary.median` is null (e.g., fewer than 3 valid role-matched postings), explicitly state that "
        "compensation benchmarks are withheld due to insufficient sample size—do NOT invent a median. "
        "Use `effective_location` (not just the original requested city) if the search was broadened on retry. "
        "Note: `remote_only: false` means the user did NOT restrict the search to remote roles—"
        "do NOT describe it as a preference for non-remote or on-site roles. "
        "Note: `recency_15_30d` counts postings aged 15–30 days, and `recency_30d_plus` counts ONLY postings older than 30 days. "
        "Set `hiring_outlook` to 'Favourable', 'Competitive', 'Hard to fill', or 'Unavailable' based on competing "
        "listing volume, recent posting velocity, seniority/skill scarcity, and data availability. "
        "Format currency amounts cleanly with currency symbols and thousands separators rounded to whole units "
        "(e.g., $126,883 or ₹1,450,000). "
        "Clearly mention any confidence warnings, broadened search retries, or predicted-salary caveats."
    )


def build_narrative_messages(
    *,
    parsed: ParsedQuery,
    effective_location: str,
    retry_count: int,
    analytics: MarketAnalytics,
    fetch_errors: list[str],
) -> list[SystemMessage | HumanMessage]:
    """Build chat messages for MarketBrief narrative synthesis."""
    user_payload = json.dumps(
        {
            "parsed_query": parsed.model_dump(),
            "effective_location": effective_location,
            "retry_count": retry_count,
            "analytics": analytics.model_dump(),
            "fetch_errors": fetch_errors,
        },
        indent=2,
    )
    return [
        SystemMessage(content=build_narrative_system_prompt()),
        HumanMessage(content=user_payload),
    ]
