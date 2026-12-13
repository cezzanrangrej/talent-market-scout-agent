"""Deterministic analytics invocation, rejection brief, and narrative brief synthesis."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage

from src import llm as llm_client
from src.adzuna import COUNTRY_CURRENCY, normalize_country_code
from src.analytics import MIN_SALARY_SAMPLE_FOR_MEDIAN, run_market_analytics
from src.prompts import build_narrative_messages
from src.state import (
    AgentState,
    ConfidenceAssessment,
    MarketAnalytics,
    MarketBrief,
    ParsedQuery,
    SalaryStats,
    UserPreferences,
    VolumeMetrics,
)


def reject_node(state: AgentState) -> dict[str, Any]:
    """Terminate out-of-scope or preference-only inputs cleanly without calling job search APIs."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    prefs = UserPreferences.model_validate(state.get("user_preferences") or {})
    raw_query = (state.get("raw_query") or "").strip()
    user_clarification = (state.get("user_clarification") or "").strip()
    reason = (
        parsed.off_topic_reason
        or "Input does not specify a job role, skill, or hiring market to benchmark."
    )
    is_pref_update = reason.startswith("Saved preference:")

    cur = normalize_country_code(parsed.country)
    analytics_cur = prefs.preferred_currency or COUNTRY_CURRENCY.get(cur, "USD")
    analytics = MarketAnalytics(
        salary=SalaryStats(currency=analytics_cur),
        volume=VolumeMetrics(),
        confidence=ConfidenceAssessment(
            score=0.0,
            level="low",
            factors={"domain_guard": 0.0},
            warnings=[reason],
        ),
        sample_postings=[],
    )

    if is_pref_update:
        headline = "Preferences Updated"
        summary = (
            f"{reason} Your preference is stored in long-term memory for upcoming runs. "
            "Enter a target job role to benchmark salaries in your preferred currency."
        )
    else:
        headline = "Out of Scope: Talent Market Queries Only"
        summary = (
            "I am a Talent Market Scout built strictly to benchmark job markets, active hiring demand, "
            f"skills, and compensation. {reason} No job-board search was run."
        )
    brief = MarketBrief(
        headline=headline,
        hiring_outlook="Unavailable",
        executive_summary=summary,
        compensation_insights=[
            reason
            if is_pref_update
            else "No job search was executed because no valid hiring role was provided."
        ],
        demand_and_hiring_signals=["Zero job-board queries were sent to Adzuna."],
        skill_and_employer_landscape=[],
        caveats_and_confidence=[reason],
        recommended_actions=[
            "Enter a target job title and optional location (for example: 'ML engineers in Hyderabad', "
            "'Backend developers in Pune', or 'Senior Data Engineer in Austin, TX').",
        ],
    )
    brief_markdown = (
        f"# {brief.headline}\n\n"
        f"> **Status:** `{'preferences-updated' if is_pref_update else 'out-of-scope'}` | "
        "**Hiring Outlook:** `Unavailable`\n\n"
        f"## Summary\n{summary}\n\n"
        "## Try Asking For\n"
        + "\n".join(f"- {act}" for act in brief.recommended_actions)
        + "\n"
    )
    brief_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live",
        "out_of_scope": True,
        "preference_updated": is_pref_update,
        "off_topic_reason": reason,
        "user_preferences": prefs.model_dump(),
        "raw_query": raw_query,
        "user_clarification": user_clarification or None,
        "retry_count": 0,
        "effective_location": None,
        "parsed_query": parsed.model_dump(),
        "search_plan": None,
        "analytics": analytics.model_dump(),
        "brief": brief.model_dump(),
        "fetch_errors": [],
    }

    return {
        "out_of_scope": True,
        "needs_clarification": False,
        "fatal_error": False,
        "raw_jobs": [],
        "deduped_jobs": [],
        "total_market_count": 0,
        "fetch_errors": [],
        "analytics": analytics.model_dump(),
        "brief_structured": brief.model_dump(),
        "brief_markdown": brief_markdown,
        "brief_json": brief_json,
        "messages": [AIMessage(content=brief_markdown)],
        "trace": [f"reject: {'pref_saved' if is_pref_update else 'out_of_scope'} ({reason[:100]})"],
    }


def analyze_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic Python analytics over deduplicated postings."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    prefs = UserPreferences.model_validate(state.get("user_preferences") or {})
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
        target_role=parsed.role,
        preferred_currency=prefs.preferred_currency,
    )

    fx_note = (
        f" (converted from {analytics.salary.native_currency})"
        if analytics.salary.native_currency
        else ""
    )
    return {
        "analytics": analytics.model_dump(),
        "trace": [
            f"analyze: median={analytics.salary.median} {analytics.salary.currency}{fx_note}, "
            f"valid_salaries={analytics.salary.total_with_salary}, "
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
    effective_location: str | None = None,
) -> MarketBrief:
    """Create a grounded MarketBrief directly from deterministic analytics."""
    sal = analytics.salary
    vol = analytics.volume
    conf = analytics.confidence
    loc_label = effective_location or parsed.location or parsed.country.upper()

    headline = f"Talent Market Brief: {parsed.role or 'Target Role'} ({loc_label})"

    if vol.deduped_count == 0 or (fetch_errors and vol.deduped_count < 5):
        outlook = "Unavailable"
    elif vol.total_api_count >= 500 or (
        parsed.seniority in {"senior", "staff", "lead", "executive"} and vol.deduped_count < 15
    ):
        outlook = "Hard to fill"
    elif vol.total_api_count >= 100 or vol.recency_7d >= 5:
        outlook = "Competitive"
    else:
        outlook = "Favourable"

    is_auth_error = any(
        tok in err.lower()
        for err in fetch_errors
        for tok in ("401", "403", "adzuna_app_id", "adzuna_app_key", "authentication failed")
    )

    if vol.deduped_count == 0 and is_auth_error:
        exec_summary = (
            f"The Adzuna search for '{parsed.role}' in {loc_label} failed due to invalid or missing "
            "Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY). Hiring outlook is unavailable "
            "and confidence is 0.00 until valid API credentials are configured."
        )
    elif vol.deduped_count == 0:
        exec_summary = (
            f"No active postings matched '{parsed.role}' in {loc_label} across the executed queries. "
            "Hiring outlook is unavailable and confidence is low; broaden role keywords, check synonyms, "
            "or widen location filters."
        )
    else:
        median_str = (
            f"{_fmt_money(sal.median, sal.currency)} ({sal.currency})"
            if sal.median is not None
            else f"withheld (only {sal.total_with_salary} valid role-matched salary sample(s); min {MIN_SALARY_SAMPLE_FOR_MEDIAN} required)"
        )
        emp_disc = sal.reported_count / vol.deduped_count
        exec_summary = (
            f"Analyzed {vol.deduped_count} unique active postings (from {vol.fetched_count} fetched; "
            f"{vol.total_api_count:,} total market listings reported by Adzuna) for {parsed.role} in {loc_label}. "
            f"Median midpoint compensation is {median_str} across {sal.total_with_salary} "
            f"valid priced roles ({emp_disc:.1%} employer-reported; {sal.coverage_ratio:.0%} incl. estimates), "
            f"with {vol.remote_share:.0%} remote share and {conf.level.upper()} data confidence ({conf.score:.2f}/1.00)."
        )

    comp_insights: list[str] = []
    if sal.median is not None:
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
            f"({sal.missing_count} postings omitted, off-title, or had outlier ranges)."
            + (
                f" Reported-only median: {_fmt_money(sal.reported_median, sal.currency)}."
                if sal.reported_median is not None
                else ""
            )
        )
    elif sal.total_with_salary > 0:
        comp_insights.append(
            f"Insufficient valid role-matched salary data ({sal.total_with_salary} posting(s); minimum "
            f"{MIN_SALARY_SAMPLE_FOR_MEDIAN} required) to report a reliable median or percentile band."
        )
        comp_insights.append(
            f"Observed valid midpoint range: {_fmt_money(sal.min, sal.currency)} to {_fmt_money(sal.max, sal.currency)} "
            f"({sal.reported_count} reported / {sal.predicted_count} predicted)."
        )
    else:
        comp_insights.append(
            "No valid role-matched salary ranges were disclosed in the retrieved postings (after excluding off-title listings and extreme outlier spreads)."
        )

    demand_signals = [
        f"Total market depth: {vol.total_api_count:,} active listings reported; {vol.deduped_count} unique postings analyzed after removing {vol.duplicate_count} duplicate(s) ({vol.duplicate_rate:.0%} overlap).",
        f"Work mode: {vol.remote_count} remote-tagged postings ({vol.remote_share:.0%} of sample).",
        (
            f"Freshness: {vol.recency_7d} posted within 7 days, {vol.recency_14d} within 8-14 days, "
            f"{vol.recency_15_30d} within 15-30 days, {vol.recency_30d_plus} posted 30+ days ago."
        ),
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

    if vol.deduped_count == 0:
        if is_auth_error or fetch_errors:
            actions = [
                "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY in .env (or pass --mock for offline testing) and re-run.",
                f"Confirm country code '{parsed.country}' is active for your Adzuna API credentials.",
                "Check network connectivity and API quota limits if transient errors persist.",
            ]
        else:
            actions = [
                "Broaden role keywords or test common title synonyms (removing niche qualifiers).",
                "Widen or remove the location filter to include country-wide or major metro hubs.",
                "Collect direct compensation benchmarks via recruiter outreach when public job-board volume is zero.",
            ]
    else:
        work_mode_action = (
            f"Emphasize remote collaboration norms and clear regional pay-band boundaries, "
            f"as {vol.remote_share:.0%} of sampled roles explicitly tag remote work."
            if parsed.remote_only
            else "Include remote or hybrid flexibility in job specs to stay competitive."
            if vol.remote_share >= 0.25
            else "Highlight on-site/hybrid perks, as the sampled market skews predominantly location-bound."
        )

        actions = [
            "Anchor target compensation offers near the P50-P75 range for competitive senior/specialized candidates."
            if sal.median is not None
            else "Collect direct comp benchmarks via recruiter screen since valid public salary disclosure is insufficient.",
            f"Prioritize screening for high-frequency skills ({', '.join(s.name for s in vol.top_skills[:3])})."
            if vol.top_skills
            else "Refine role keywords to capture clearer technical skill requirements.",
            work_mode_action,
        ]

    return MarketBrief(
        headline=headline,
        hiring_outlook=outlook,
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
    fetch_errors: list[str],
    effective_location: str | None = None,
) -> str:
    """Render deterministic analytics and synthesized brief into clean Markdown."""
    sal = analytics.salary
    vol = analytics.volume
    conf = analytics.confidence
    cur = sal.currency
    emp_disc_rate = (sal.reported_count / vol.deduped_count) if vol.deduped_count > 0 else 0.0
    loc_display = effective_location or parsed.location or "Country-wide"

    lines: list[str] = [
        f"# {brief.headline}",
        "",
        "> **Data Mode:** `live-adzuna` | "
        f"**Country:** `{parsed.country.upper()}` | "
        f"**Location Filter:** `{loc_display}` | "
        f"**Hiring Outlook:** `{brief.hiring_outlook}` | "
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
        f"| Freshness (<=7d / 8-14d / 15-30d / >30d) | {vol.recency_7d} / {vol.recency_14d} / {vol.recency_15_30d} / {vol.recency_30d_plus} |",
        f"| Salary Coverage (Valid Role-Matched) | {sal.coverage_ratio:.1%} ({sal.total_with_salary}/{vol.deduped_count}) |",
        f"| Employer Pay Disclosure Rate | {emp_disc_rate:.1%} ({sal.reported_count}/{vol.deduped_count}) |",
        f"| Reported vs. Predicted Salaries | {sal.reported_count} reported / {sal.predicted_count} predicted |",
        f"| Median Midpoint Salary | {_fmt_money(sal.median, cur)} |",
        f"| Reported-Only Median Salary | {_fmt_money(sal.reported_median, cur)} |",
        f"| P25 – P75 Range (IQR) | {_fmt_money(sal.p25, cur)} – {_fmt_money(sal.p75, cur)} ({_fmt_money(sal.iqr, cur)}) |",
        f"| P10 / P90 | {_fmt_money(sal.p10, cur)} / {_fmt_money(sal.p90, cur)} |",
    ]
    if sal.native_currency and sal.fx_rate_applied:
        lines.append(
            f"| Currency Conversion (User Pref) | Native {sal.native_currency} -> {cur} (@ {sal.fx_rate_applied:.4f}) |"
        )
    lines.extend(["", "## Compensation Insights"])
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
        sample_cur = sal.native_currency or cur
        lines.extend(["", "## Sample Cited Postings"])
        for post in analytics.sample_postings:
            s_min = _fmt_money(post.get("salary_min"), sample_cur)
            s_max = _fmt_money(post.get("salary_max"), sample_cur)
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


_CURRENCY_AMOUNT_RE = re.compile(
    r"(?:[$£€₹]|(?:USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|NZD|BRL|MXN|PLN|ZAR)\s+)\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)
_PERCENTILE_LABEL_RE = re.compile(r"\bP(?:10|25|50|75|90)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])")
_STANDARD_DOMAIN_NUMBERS = {0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 10.0, 14.0, 15.0, 25.0, 30.0, 50.0, 75.0, 90.0, 100.0}


def _collect_allowed_numbers(
    analytics: MarketAnalytics,
    parsed: ParsedQuery,
    retry_count: int,
) -> set[float]:
    """Collect exact and formatted numeric values present in deterministic analytics."""
    allowed: set[float] = set(_STANDARD_DOMAIN_NUMBERS)
    allowed.add(float(MIN_SALARY_SAMPLE_FOR_MEDIAN))
    allowed.add(float(retry_count))
    allowed.add(float(parsed.max_days_old))
    allowed.add(float(parsed.results_per_query))

    def _add_val(val: float) -> None:
        allowed.add(float(val))
        allowed.add(float(int(val)))
        allowed.add(float(round(val)))
        allowed.add(float(round(val, 1)))
        allowed.add(float(round(val, 2)))
        allowed.add(float(round(val, 3)))
        if 0.0 <= val <= 1.0:
            pct = val * 100.0
            allowed.add(float(pct))
            allowed.add(float(int(pct)))
            allowed.add(float(round(pct)))
            allowed.add(float(round(pct, 1)))
            allowed.add(float(round(pct, 2)))

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            _add_val(float(obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"id", "redirect_url"}:
                    continue
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(analytics.model_dump())

    sal = analytics.salary
    vol = analytics.volume
    if vol.deduped_count > 0:
        _add_val(sal.reported_count / vol.deduped_count)
        _add_val(sal.predicted_count / vol.deduped_count)
    if sal.total_with_salary > 0:
        _add_val(sal.reported_count / sal.total_with_salary)
        _add_val(sal.predicted_count / sal.total_with_salary)

    for text in analytics.confidence.warnings:
        for tok in _NUMBER_TOKEN_RE.findall(text):
            _add_val(float(tok.replace(",", "")))

    return allowed


def validate_market_brief(
    brief: MarketBrief,
    analytics: MarketAnalytics,
    parsed: ParsedQuery,
    retry_count: int = 0,
) -> None:
    """Validate MarketBrief completeness and ensure numbers/salaries match deterministic analytics."""
    if not brief.headline.strip() or not brief.executive_summary.strip():
        raise ValueError("MarketBrief headline and executive_summary must be non-empty.")

    list_fields = (
        brief.compensation_insights,
        brief.demand_and_hiring_signals,
        brief.skill_and_employer_landscape,
        brief.caveats_and_confidence,
        brief.recommended_actions,
    )
    for items in list_fields:
        if any(not str(item).strip() for item in items):
            raise ValueError("MarketBrief list sections must not contain blank items.")

    all_text_parts = [brief.headline, brief.executive_summary]
    for items in list_fields:
        all_text_parts.extend(items)
    combined_text = "\n".join(all_text_parts)

    # Reject hallucinated salary amounts when no valid salary postings exist
    if analytics.salary.median is None and analytics.salary.total_with_salary == 0:
        if _CURRENCY_AMOUNT_RE.search(combined_text):
            raise ValueError(
                "MarketBrief cited currency salary figures despite zero valid salary samples."
            )

    allowed = _collect_allowed_numbers(analytics, parsed, retry_count)
    cleaned_for_nums = _URL_RE.sub(" ", combined_text)
    cleaned_for_nums = _PERCENTILE_LABEL_RE.sub(" ", cleaned_for_nums)
    for raw_tok in _NUMBER_TOKEN_RE.findall(cleaned_for_nums):
        num = float(raw_tok.replace(",", ""))
        if not any(abs(num - cand) <= 1e-4 for cand in allowed):
            raise ValueError(
                f"MarketBrief contained ungrounded numeric value '{raw_tok}' not present in analytics."
            )


def brief_node(state: AgentState) -> dict[str, Any]:
    """Synthesize final structured JSON and Markdown Talent Market Brief."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    analytics = MarketAnalytics.model_validate(state.get("analytics") or {})
    fetch_errors = state.get("fetch_errors") or []
    retry_count = int(state.get("retry_count") or 0)
    effective_country = normalize_country_code(parsed.country, default="us")
    effective_location = state.get("effective_location") or parsed.location or f"{effective_country.upper()} (Country-wide)"

    brief_source = "deterministic"
    llm = llm_client._get_llm()
    has_usable_data = analytics.volume.deduped_count > 0 and not (
        fetch_errors and analytics.volume.deduped_count < 5
    )

    if llm is not None and has_usable_data:
        fallback_llm = llm_client._get_fallback_llm(llm)

        def _validate_brief(brief: MarketBrief) -> None:
            validate_market_brief(
                brief,
                analytics=analytics,
                parsed=parsed,
                retry_count=retry_count,
            )

        try:
            brief_obj, brief_source = llm_client._invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: llm_client._build_structured_runnable(
                    candidate, MarketBrief, validator=_validate_brief
                ),
                messages=build_narrative_messages(
                    parsed=parsed,
                    effective_location=effective_location,
                    retry_count=retry_count,
                    analytics=analytics,
                    fetch_errors=fetch_errors,
                ),
            )
        except Exception as exc:
            brief_source = f"fallback({type(exc).__name__}: {str(exc)[:80]})"
            brief_obj = _build_deterministic_brief(
                parsed, analytics, fetch_errors, effective_location=effective_location
            )
    else:
        brief_obj = _build_deterministic_brief(
            parsed, analytics, fetch_errors, effective_location=effective_location
        )

    brief_markdown = render_brief_markdown(
        parsed=parsed,
        analytics=analytics,
        brief=brief_obj,
        fetch_errors=fetch_errors,
        effective_location=effective_location,
    )

    brief_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live",
        "raw_query": state.get("raw_query") or "",
        "user_clarification": state.get("user_clarification"),
        "user_preferences": state.get("user_preferences"),
        "retry_count": retry_count,
        "effective_location": effective_location,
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
        "trace": [f"brief: synthesized JSON and Markdown report [source={brief_source}]"],
    }
