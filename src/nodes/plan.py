"""Adzuna SearchPlan planning node using bound search_adzuna_jobs tool calls."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda

from src.nodes import _llm as llm_client
from src.state import AgentState, ParsedQuery, SearchPlan, SearchQuerySpec
from src.tools import normalize_country_code, search_adzuna_jobs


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
    per_page = 50  # Use Adzuna's max page size so 2 pages collect up to 100 listings

    queries: list[SearchQuerySpec] = [
        SearchQuerySpec(
            label="primary_page_1",
            country=parsed.country,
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
                country=parsed.country,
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
                country=parsed.country,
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
            f"in country='{parsed.country}'"
            + (f" (where='{parsed.location}')" if parsed.location else "")
            + " keeping location scope consistent across pages."
        ),
        queries=queries,
    )


def _plan_from_tool_calls(
    tool_calls: list[dict[str, Any]],
    parsed: ParsedQuery,
    rationale: str = "",
) -> SearchPlan | None:
    """Convert LLM-emitted search_adzuna_jobs tool calls into a validated SearchPlan."""
    queries: list[SearchQuerySpec] = []
    for idx, tc in enumerate(tool_calls):
        if tc.get("name") != search_adzuna_jobs.name:
            continue
        args = dict(tc.get("args") or {})
        what = str(args.get("what") or parsed.role or "Software Engineer").strip()
        page = max(1, min(10, int(args.get("page") or (idx + 1))))
        slug = re.sub(r"[^a-z0-9]+", "_", what.lower()).strip("_") or "query"
        label = f"{slug}_page_{page}"
        where = parsed.location if parsed.location else (args.get("where") or None)
        queries.append(
            SearchQuerySpec(
                label=label,
                country=normalize_country_code(args.get("country"), default=parsed.country),
                what=what,
                where=where,
                results_per_page=50,
                max_days_old=max(1, min(90, int(args.get("max_days_old") or parsed.max_days_old))),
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
            first.model_copy(update={"label": f"{first.label}_page_2", "page": first.page + 1})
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
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    mock_mode = bool(state.get("mock_mode", False))
    plan_source = "deterministic"
    llm = llm_client._get_llm(mock_mode=mock_mode)

    if llm is not None:
        fallback_llm = llm_client._get_fallback_llm(llm, mock_mode=mock_mode)
        prompt = (
            "You are planning job-market queries using the `search_adzuna_jobs` tool. "
            "Emit 2 `search_adzuna_jobs` tool calls for the parsed request: "
            "Call 1 should closely match the requested role, keywords, and location (page=1). "
            "Call 2 should fetch page=2 for depth OR a closely related role synonym in the SAME location. "
            "CRITICAL: If `location` is specified, keep `where` set to that exact location on EVERY tool call "
            "so out-of-region postings do not contaminate local compensation metrics. "
            f"Country must remain '{parsed.country}'. Set results_per_page=50 on every call."
        )
        try:
            plan, plan_source = llm_client._invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: _build_plan_runnable(candidate, parsed),
                messages=[
                    SystemMessage(content=prompt),
                    HumanMessage(content=parsed.model_dump_json(indent=2)),
                ],
                tag_suffix="bind_tools",
            )
        except Exception as exc:
            plan_source = f"fallback({type(exc).__name__}: {str(exc)[:80]})"
            plan = _build_deterministic_plan(parsed)
    else:
        plan = _build_deterministic_plan(parsed)

    initial_effective_loc = parsed.location or f"{parsed.country.upper()} (Country-wide)"

    return {
        "search_plan": plan.model_dump(),
        "retry_count": 0,
        "fatal_error": False,
        "effective_location": initial_effective_loc,
        "trace": [
            f"plan: {len(plan.queries)} queries ({[q.label for q in plan.queries]}) [source={plan_source}]"
        ],
    }
