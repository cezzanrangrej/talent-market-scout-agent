"""Adzuna SearchPlan planning node using bound search_adzuna_jobs tool calls."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda

from src import llm as llm_client
from src.adzuna import normalize_country_code, search_adzuna_jobs
from src.config import get_max_results_per_query
from src.prompts import build_plan_messages
from src.state import AgentState, ParsedQuery, SearchPlan, SearchQuerySpec


def _resolve_results_per_query(parsed: ParsedQuery, raw_parsed: dict[str, Any] | None = None) -> int:
    """Resolve effective per-page query cap bounded by SCOUT_MAX_RESULTS_PER_QUERY."""
    env_cap = get_max_results_per_query()
    if raw_parsed is not None and "results_per_query" not in raw_parsed:
        return env_cap
    return max(5, min(env_cap, parsed.results_per_query))


def _build_deterministic_plan(parsed: ParsedQuery) -> SearchPlan:
    role_what = parsed.role.strip()
    if not role_what:
        raise ValueError("Cannot build a SearchPlan without a target role.")
    effective_country = normalize_country_code(parsed.country, default="us")
    if parsed.keywords:
        top_kws = [kw for kw in parsed.keywords if kw.lower() not in role_what.lower()][:2]
        primary_what = f"{role_what} {' '.join(top_kws)}".strip()
    else:
        primary_what = role_what

    full_time_flag = True if parsed.employment_type == "full_time" else None
    permanent_flag = True if parsed.employment_type == "permanent" else None
    contract_flag = True if parsed.employment_type == "contract" else None
    per_page = _resolve_results_per_query(parsed)

    queries: list[SearchQuerySpec] = [
        SearchQuerySpec(
            label="primary_page_1",
            country=effective_country,
            what=primary_what,
            where=parsed.location,
            results_per_page=per_page,
            max_days_old=parsed.max_days_old,
            full_time=full_time_flag,
            permanent=permanent_flag,
            contract=contract_flag,
            page=1,
        )
    ]

    if parsed.remote_only:
        queries.append(
            SearchQuerySpec(
                label="remote_variant",
                country=effective_country,
                what=f"{role_what} remote",
                where=parsed.location,
                results_per_page=per_page,
                max_days_old=parsed.max_days_old,
                page=1,
            )
        )
    else:
        # Paginate locally to collect up to 100 postings without mixing out-of-region results
        queries.append(
            SearchQuerySpec(
                label="primary_page_2",
                country=effective_country,
                what=primary_what,
                where=parsed.location,
                results_per_page=per_page,
                max_days_old=parsed.max_days_old,
                full_time=full_time_flag,
                permanent=permanent_flag,
                contract=contract_flag,
                page=2,
            )
        )

    return SearchPlan(
        rationale=(
            f"Run paginated search (up to {per_page * len(queries)} listings) for '{primary_what}' "
            f"in country='{effective_country}'"
            + (f" (where='{parsed.location}')" if parsed.location else "")
            + " keeping location scope consistent across pages."
        ),
        queries=queries,
    )


def _parse_int_arg(value: Any, *, field_name: str, min_val: int, max_val: int, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"Tool arg '{field_name}' must be an integer, got bool.")
    try:
        parsed_int = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tool arg '{field_name}' must be an integer, got {value!r}.") from exc
    if not (min_val <= parsed_int <= max_val):
        raise ValueError(f"Tool arg '{field_name}'={parsed_int} out of bounds [{min_val}, {max_val}].")
    return parsed_int


def _plan_from_tool_calls(
    tool_calls: list[dict[str, Any]],
    parsed: ParsedQuery,
    rationale: str = "",
) -> SearchPlan | None:
    """Convert LLM-emitted search_adzuna_jobs tool calls into a validated SearchPlan."""
    target_country = normalize_country_code(parsed.country, default="us")
    queries: list[SearchQuerySpec] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict) or tc.get("name") != search_adzuna_jobs.name:
            continue
        raw_args = tc.get("args")
        if not isinstance(raw_args, dict):
            raise ValueError("Tool call args must be a dict.")
        args = dict(raw_args)

        what = str(args.get("what") or "").strip()
        if not what:
            raise ValueError("Tool call missing non-empty 'what' search terms.")

        raw_country = str(args.get("country") or "").strip()
        if raw_country:
            norm_call_country = normalize_country_code(raw_country, default="")
            if norm_call_country != target_country:
                raise ValueError(
                    f"Tool call country '{raw_country}' does not match target '{target_country}'."
                )

        raw_where = args.get("where")
        if parsed.location:
            if raw_where is not None and str(raw_where).strip():
                if str(raw_where).strip().lower() != parsed.location.strip().lower():
                    raise ValueError(
                        f"Tool call where '{raw_where}' drifted from requested location '{parsed.location}'."
                    )
            where: str | None = parsed.location
        else:
            if raw_where is not None and str(raw_where).strip():
                raise ValueError(
                    f"Tool call set unexpected where='{raw_where}' for a country-wide query."
                )
            where = None

        page = _parse_int_arg(args.get("page"), field_name="page", min_val=1, max_val=10, default=idx + 1)
        max_days_old = _parse_int_arg(
            args.get("max_days_old"), field_name="max_days_old", min_val=1, max_val=90, default=parsed.max_days_old
        )
        max_per_page = _resolve_results_per_query(parsed)
        raw_rpp = args.get("results_per_page")
        if raw_rpp is None or isinstance(raw_rpp, bool):
            results_per_page = max_per_page
        else:
            try:
                parsed_rpp = int(raw_rpp)
                results_per_page = max(5, min(max_per_page, parsed_rpp)) if parsed_rpp > 0 else max_per_page
            except (TypeError, ValueError):
                results_per_page = max_per_page

        slug = re.sub(r"[^a-z0-9]+", "_", what.lower()).strip("_") or "query"
        label = f"{slug}_page_{page}"
        queries.append(
            SearchQuerySpec(
                label=label,
                country=target_country,
                what=what,
                where=where,
                results_per_page=results_per_page,
                max_days_old=max_days_old,
                full_time=args.get("full_time"),
                permanent=args.get("permanent"),
                contract=args.get("contract"),
                page=page,
            )
        )
        if len(queries) >= 4:
            break

    if not queries:
        return None
    if len(queries) == 1:
        first = queries[0]
        queries.append(
            first.model_copy(update={"label": f"{first.label}_page_2", "page": min(10, first.page + 1)})
        )
    return SearchPlan(
        rationale=rationale or f"Tool-planned search for '{parsed.role}' via {search_adzuna_jobs.name}.",
        queries=queries,
    )


def _build_plan_runnable(candidate_llm: Any, parsed: ParsedQuery) -> Runnable[Any, SearchPlan]:
    """Bind search_adzuna_jobs tool and validate emitted tool calls inside the retry/fallback chain."""

    def _parse_msg(ai_msg: Any) -> SearchPlan:
        plan = _plan_from_tool_calls(
            getattr(ai_msg, "tool_calls", None) or [],
            parsed=parsed,
            rationale=str(getattr(ai_msg, "content", "") or "").strip(),
        )
        if plan is None:
            raise ValueError("Model returned no valid search_adzuna_jobs tool calls")
        return plan

    return candidate_llm.bind_tools([search_adzuna_jobs], tool_choice="required") | RunnableLambda(
        _parse_msg
    )


def plan_node(state: AgentState) -> dict[str, Any]:
    """Generate a targeted 2-query Adzuna SearchPlan using bound search_adzuna_jobs tool calls."""
    raw_parsed = state.get("parsed_query") or {}
    parsed = ParsedQuery.model_validate(raw_parsed)
    effective_rpp = _resolve_results_per_query(parsed, raw_parsed=raw_parsed)
    if parsed.results_per_query != effective_rpp:
        parsed = parsed.model_copy(update={"results_per_query": effective_rpp})
    plan_source = "deterministic"
    llm = llm_client._get_llm()

    if llm is not None:
        fallback_llm = llm_client._get_fallback_llm(llm)
        try:
            plan, plan_source = llm_client._invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: _build_plan_runnable(candidate, parsed),
                messages=build_plan_messages(parsed),
                tag_suffix="bind_tools",
            )
        except Exception as exc:
            plan_source = f"fallback({type(exc).__name__}: {str(exc)[:80]})"
            plan = _build_deterministic_plan(parsed)
    else:
        plan = _build_deterministic_plan(parsed)

    effective_country = normalize_country_code(parsed.country, default="us")
    initial_effective_loc = parsed.location or f"{effective_country.upper()} (Country-wide)"

    return {
        "search_plan": plan.model_dump(),
        "retry_count": 0,
        "fatal_error": False,
        "effective_location": initial_effective_loc,
        "trace": [
            f"plan: {len(plan.queries)} queries ({[q.label for q in plan.queries]}) [source={plan_source}]"
        ],
    }
