"""Job fetching via search_adzuna_jobs tool and sparse-sample broadening nodes."""

from __future__ import annotations

import re
from typing import Any

from src.config import get_max_results_per_query
from src.state import AgentState, ParsedQuery, SearchPlan, SearchQuerySpec
from src.adzuna import (
    AdzunaConfigError,
    dedupe_jobs,
    fetch_adzuna_jobs,
    normalize_country_code,
    search_adzuna_jobs,
)

_DEFAULT_FETCH_ADZUNA_JOBS = fetch_adzuna_jobs

SENIORITY_PREFIX_RE = re.compile(
    r"^\s*(?:senior|sr\.?|staff|lead|principal|junior|jr\.?|mid[-\s]?level)\s+",
    re.IGNORECASE,
)

US_STATE_NAMES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}


def fetch_node(state: AgentState) -> dict[str, Any]:
    """Execute planned Adzuna queries via search_adzuna_jobs @tool with retry and cumulative deduplication."""
    plan = SearchPlan.model_validate(state.get("search_plan") or {})
    retry_count = int(state.get("retry_count") or 0)

    # Preserve previously fetched jobs/errors across broaden retries
    raw_jobs: list[dict[str, Any]] = list(state.get("raw_jobs") or []) if retry_count > 0 else []
    fetch_errors: list[str] = list(state.get("fetch_errors") or []) if retry_count > 0 else []
    max_api_count = int(state.get("total_market_count") or 0) if retry_count > 0 else 0
    fatal_error = bool(state.get("fatal_error", False)) if retry_count > 0 else False

    for spec in plan.queries:
        try:
            if fetch_adzuna_jobs is _DEFAULT_FETCH_ADZUNA_JOBS:
                result = search_adzuna_jobs.invoke(
                    {
                        "what": spec.what,
                        "where": spec.where,
                        "country": spec.country,
                        "results_per_page": spec.results_per_page,
                        "max_days_old": spec.max_days_old,
                        "page": spec.page,
                        "full_time": spec.full_time,
                        "permanent": spec.permanent,
                        "contract": spec.contract,
                        "source_query": spec.label,
                    }
                )
            else:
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
                )
            max_api_count = max(max_api_count, int(result.get("count") or 0))
            raw_jobs.extend(result.get("jobs") or [])
        except AdzunaConfigError as exc:
            fatal_error = True
            fetch_errors.append(f"[{spec.label}] {exc}")
            break
        except Exception as exc:
            fetch_errors.append(f"[{spec.label}] {exc}")

    deduped = dedupe_jobs(raw_jobs)
    deduped_dicts = [job.model_dump() for job in deduped]

    return {
        "raw_jobs": raw_jobs,
        "deduped_jobs": deduped_dicts,
        "total_market_count": max_api_count,
        "fetch_errors": fetch_errors,
        "fatal_error": fatal_error,
        "trace": [
            f"fetch(attempt={retry_count + 1}): raw={len(raw_jobs)}, deduped={len(deduped_dicts)}, "
            f"api_count={max_api_count}, errors={len(fetch_errors)}"
            + (", fatal_error=True" if fatal_error else "")
        ],
    }


def _widen_location(location: str | None) -> str | None:
    """Broaden 'City, ST' to parent state/region; otherwise broaden to country-wide (None)."""
    if not location:
        return None
    parts = [p.strip() for p in location.split(",") if p.strip()]
    if len(parts) >= 2:
        region = parts[-1]
        return US_STATE_NAMES.get(region.upper(), region)
    return None


def broaden_node(state: AgentState) -> dict[str, Any]:
    """Broaden search criteria in controlled steps when initial postings are below threshold."""
    raw_parsed = state.get("parsed_query") or {}
    parsed = ParsedQuery.model_validate(raw_parsed)
    retry_count = int(state.get("retry_count") or 0) + 1

    base_role = parsed.role.strip()
    if not base_role:
        raise ValueError("Cannot broaden search without a target role.")
    effective_country = normalize_country_code(parsed.country, default="us")
    relaxed_role = SENIORITY_PREFIX_RE.sub("", base_role).strip() or base_role
    env_cap = get_max_results_per_query()
    raw_rpp = env_cap if "results_per_query" not in raw_parsed else parsed.results_per_query
    per_page = max(5, min(env_cap, raw_rpp))

    if retry_count == 1:
        what_query = relaxed_role
        where_query = parsed.location
        max_days = 90
        strategy = f"retry 1: relaxed role='{what_query}', max_days_old={max_days}, where='{where_query}'"
        label = "broaden_retry_1_local"
    else:
        what_query = relaxed_role
        where_query = _widen_location(parsed.location)
        max_days = 90
        strategy = (
            f"retry 2: widened location='{where_query or 'country-wide'}', "
            f"role='{what_query}', max_days_old={max_days}"
        )
        label = "broaden_retry_2_regional"

    if retry_count >= 2 and parsed.location and where_query != parsed.location:
        target_label = where_query or f"{effective_country.upper()} (Country-wide)"
        effective_loc = f"{target_label} (broadened from {parsed.location})"
    else:
        effective_loc = where_query or parsed.location or f"{effective_country.upper()} (Country-wide)"

    broadened_plan = SearchPlan(
        rationale=f"Broadened search after sparse initial sample ({strategy}).",
        queries=[
            SearchQuerySpec(
                label=label,
                country=effective_country,
                what=what_query,
                where=where_query,
                results_per_page=per_page,
                max_days_old=max_days,
                page=1,
            )
        ],
    )

    return {
        "search_plan": broadened_plan.model_dump(),
        "retry_count": retry_count,
        "effective_location": effective_loc,
        "trace": [f"broaden: {strategy} | effective_location='{effective_loc}'"],
    }
