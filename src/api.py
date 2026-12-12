"""FastAPI + Server-Sent Events web backend for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.analytics import normalize_currency_code
from src.graph import MAX_BROADEN_RETRIES, MIN_POSTINGS_THRESHOLD, build_graph
from src.nodes import get_user_preferences, save_user_preferences
from src.state import UserPreferences
from src.tools import normalize_country_code

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

COUNTRY_DISPLAY_NAMES: dict[str, str] = {
    "in": "India",
    "us": "US",
    "gb": "UK",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "sg": "Singapore",
    "br": "Brazil",
    "ch": "Switzerland",
    "es": "Spain",
    "it": "Italy",
    "mx": "Mexico",
    "nz": "New Zealand",
    "pl": "Poland",
    "at": "Austria",
    "be": "Belgium",
    "za": "South Africa",
}


class RunStartRequest(BaseModel):
    """Request payload to start a new Talent Market Scout graph run."""

    query: str = Field(..., min_length=1)
    mock_mode: bool | None = None
    user_id: str = Field(default="default")


class RunResumeRequest(BaseModel):
    """Request payload to resume an interrupted run thread with user clarification."""

    answer: str = Field(..., min_length=1)


class PreferenceUpdateRequest(BaseModel):
    """Request payload to inspect or update long-term user preferences in LangGraph Store."""

    user_id: str = Field(default="default")
    preferred_currency: str | None = None
    preferred_country: str | None = None
    remote_only: bool | None = None


def _env_mock_default() -> bool:
    return os.getenv("SCOUT_MOCK_MODE", "").strip().lower() in {"1", "true", "yes"}


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or "placeholder" in lowered


def _has_adzuna_credentials() -> bool:
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    return not _is_placeholder(app_id) and not _is_placeholder(app_key)


def _country_label(country_code: str) -> str:
    norm = normalize_country_code(country_code, default="us")
    return COUNTRY_DISPLAY_NAMES.get(norm, norm.upper())


def _format_data_source_label(country_code: str, mock_mode: bool) -> str:
    mode_label = "Mock mode" if mock_mode else "Live mode"
    return f"Data source: Adzuna {_country_label(country_code)} \u00b7 {mode_label}"


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def _singular_role_word(word: str) -> str:
    lowered = word.strip().lower()
    if lowered.endswith("s") and len(lowered) > 3 and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def _format_clarification_ui(interrupt_payload: dict[str, Any], raw_query: str) -> dict[str, str]:
    """Turn LangGraph's clarify interrupt payload into concise, friendly UI copy."""
    question = str(interrupt_payload.get("question") or "").strip()
    reasons = [str(r) for r in (interrupt_payload.get("ambiguity_reasons") or []) if r]
    parsed_role = str(interrupt_payload.get("parsed_role") or "").strip()

    if parsed_role and len(parsed_role.split()) <= 2:
        singular = _singular_role_word(parsed_role.split()[-1])
        display_plural = parsed_role.strip().capitalize()
        headline = f"Which kind of {singular}, and where?"
        detail = (
            f'"{display_plural}" covers very different markets, so a search now would mix them together.'
        )
    elif raw_query.strip():
        headline = "What specific role are you looking to benchmark?"
        detail = (
            reasons[0]
            if reasons
            else "A specific job title (and optionally a city or country) is needed to avoid mixing unrelated markets."
        )
    else:
        headline = "Which role and location should we scout?"
        detail = "Please specify the target job title or specialization to benchmark."

    return {
        "headline": headline,
        "detail": detail,
        "question": question,
    }


def _describe_broaden_change(update: dict[str, Any]) -> str:
    """Summarize what broaden_node relaxed for live progress and brief banners."""
    retry_num = int(update.get("retry_count") or 1)
    effective_location = str(update.get("effective_location") or "").strip()
    plan = update.get("search_plan") or {}
    queries = plan.get("queries") or []
    first_q = queries[0] if queries else {}
    what = str(first_q.get("what") or "").strip()
    max_days = int(first_q.get("max_days_old") or 90)

    if retry_num <= 1:
        if what:
            return f"Relaxed role seniority to '{what}' and expanded lookback to {max_days} days"
        return f"Relaxed seniority filter and expanded lookback window to {max_days} days"

    if effective_location:
        clean_loc = re.sub(r"\s*\(broadened from [^)]+\)", "", effective_location).strip()
        return f"Widened location scope to {clean_loc} ({effective_location}) across {max_days} days"
    return f"Widened geographic scope to country-wide across {max_days} days"


def _build_display_title(parsed_query: dict[str, Any], raw_query: str) -> str:
    role = str(parsed_query.get("role") or "").strip()
    location = str(parsed_query.get("location") or "").strip()
    country = str(parsed_query.get("country") or "us")
    if role and location:
        return f"{role} in {location}"
    if role:
        return f"{role} ({_country_label(country)})"
    return raw_query or "Talent Market Brief"


def _build_complete_payload(
    *,
    state: dict[str, Any],
    thread_id: str,
    user_id: str,
    mock_mode: bool,
    broaden_changes: list[str],
) -> dict[str, Any]:
    parsed_query = state.get("parsed_query") or {}
    raw_query = str(state.get("raw_query") or "")
    country = str(parsed_query.get("country") or os.getenv("ADZUNA_DEFAULT_COUNTRY", "us"))

    broaden_summary = "; ".join(broaden_changes) if broaden_changes else ""
    if not broaden_summary and int(state.get("retry_count") or 0) > 0:
        eff_loc = str(state.get("effective_location") or "")
        broaden_summary = (
            f"Expanded search window/location ({eff_loc})" if eff_loc else "Expanded search parameters"
        )

    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "mock_mode": mock_mode,
        "out_of_scope": bool(state.get("out_of_scope")),
        "off_topic_reason": (
            parsed_query.get("off_topic_reason")
            or (state.get("brief_json") or {}).get("off_topic_reason")
        ),
        "raw_query": raw_query,
        "user_clarification": state.get("user_clarification"),
        "user_preferences": state.get("user_preferences") or {},
        "display_title": (
            "Not a hiring query"
            if state.get("out_of_scope")
            else _build_display_title(parsed_query, raw_query)
        ),
        "retry_count": int(state.get("retry_count") or 0),
        "effective_location": state.get("effective_location"),
        "broaden_summary": broaden_summary,
        "parsed_query": parsed_query,
        "analytics": state.get("analytics") or {},
        "brief": state.get("brief_structured") or {},
        "brief_markdown": state.get("brief_markdown") or "",
        "brief_json": state.get("brief_json") or {},
        "fetch_errors": state.get("fetch_errors") or [],
        "fatal_error": bool(state.get("fatal_error")),
        "trace": state.get("trace") or [],
        "data_source_label": _format_data_source_label(country, mock_mode),
    }


def _stream_graph_execution(
    *,
    graph: Any,
    graph_input: dict[str, Any] | Command,
    thread_id: str,
    user_id: str,
    display_query: str,
    raw_query: str,
    mock_mode: bool,
) -> Iterator[str]:
    """Stream real-time LangGraph node updates, interrupts, and final brief as SSE events."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    broaden_changes: list[str] = []
    fetch_attempt = 0
    interrupted = False

    yield _sse_event(
        "started",
        {
            "thread_id": thread_id,
            "query": display_query,
            "raw_query": raw_query,
            "mock_mode": mock_mode,
        },
    )
    yield _sse_event(
        "step",
        {"id": "intake", "title": "Read your request", "subtitle": None, "status": "running"},
    )

    try:
        for chunk in graph.stream(graph_input, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupted = True
                interrupts = chunk["__interrupt__"]
                raw_val = interrupts[0].value if interrupts else {}
                payload = raw_val if isinstance(raw_val, dict) else {"question": str(raw_val)}
                yield _sse_event(
                    "step",
                    {"id": "intake", "title": "Read your request", "subtitle": None, "status": "done"},
                )
                ui_prompt = _format_clarification_ui(payload, raw_query=raw_query)
                yield _sse_event(
                    "interrupt",
                    {
                        "thread_id": thread_id,
                        "raw_query": raw_query,
                        **ui_prompt,
                    },
                )
                break

            if "clarify" in chunk:
                continue

            if "intake" in chunk:
                intake_update = chunk["intake"] or {}
                parsed_q = intake_update.get("parsed_query") or {}
                scouting_label = _build_display_title(parsed_q, display_query)
                country = str(parsed_q.get("country") or os.getenv("ADZUNA_DEFAULT_COUNTRY", "us"))
                yield _sse_event(
                    "step",
                    {"id": "intake", "title": "Read your request", "subtitle": None, "status": "done"},
                )
                if intake_update.get("out_of_scope"):
                    yield _sse_event(
                        "step",
                        {
                            "id": "reject",
                            "title": "Checked domain scope",
                            "subtitle": parsed_q.get("off_topic_reason"),
                            "status": "running",
                        },
                    )
                elif not intake_update.get("needs_clarification"):
                    yield _sse_event(
                        "meta",
                        {
                            "scouting_label": scouting_label,
                            "data_source_label": _format_data_source_label(country, mock_mode),
                        },
                    )
                    yield _sse_event(
                        "step",
                        {
                            "id": "plan",
                            "title": "Planned the search",
                            "subtitle": None,
                            "status": "running",
                        },
                    )

            elif "reject" in chunk:
                reject_update = chunk["reject"] or {}
                reason = (reject_update.get("brief_json") or {}).get("off_topic_reason") or (
                    (reject_update.get("brief_structured") or {}).get("caveats_and_confidence") or [None]
                )[0]
                yield _sse_event(
                    "step",
                    {
                        "id": "reject",
                        "title": "Stopped before job search (outside domain)",
                        "subtitle": reason,
                        "status": "done",
                    },
                )

            elif "plan" in chunk:
                yield _sse_event(
                    "step",
                    {"id": "plan", "title": "Planned the search", "subtitle": None, "status": "done"},
                )
                yield _sse_event(
                    "step",
                    {
                        "id": f"fetch_{fetch_attempt}",
                        "title": "Fetching postings",
                        "subtitle": None,
                        "status": "running",
                    },
                )

            elif "fetch" in chunk:
                fetch_update = chunk["fetch"] or {}
                deduped_count = len(fetch_update.get("deduped_jobs") or [])
                fatal = bool(fetch_update.get("fatal_error"))
                fetch_errs = fetch_update.get("fetch_errors") or []
                will_broaden = (
                    not fatal
                    and deduped_count < MIN_POSTINGS_THRESHOLD
                    and fetch_attempt < MAX_BROADEN_RETRIES
                )

                if fatal and fetch_errs:
                    title = "Fetch stopped due to API credential/configuration error"
                    subtitle = str(fetch_errs[0])[:140]
                elif will_broaden:
                    title = (
                        f"Fetched postings: {deduped_count} found, "
                        f"below the minimum of {MIN_POSTINGS_THRESHOLD}"
                    )
                    subtitle = None
                else:
                    title = f"Fetched postings: {deduped_count} found"
                    subtitle = str(fetch_errs[0])[:140] if fetch_errs else None

                yield _sse_event(
                    "step",
                    {
                        "id": f"fetch_{fetch_attempt}",
                        "title": title,
                        "subtitle": subtitle,
                        "status": "done",
                    },
                )

                if will_broaden:
                    next_retry = fetch_attempt + 1
                    yield _sse_event(
                        "step",
                        {
                            "id": f"broaden_{next_retry}",
                            "title": f"Broadening the search, retry {next_retry} of {MAX_BROADEN_RETRIES}",
                            "subtitle": None,
                            "status": "running",
                        },
                    )
                else:
                    yield _sse_event(
                        "step",
                        {
                            "id": "analyze",
                            "title": "Analyse postings",
                            "subtitle": None,
                            "status": "running",
                        },
                    )

            elif "broaden" in chunk:
                broaden_update = chunk["broaden"] or {}
                retry_num = int(broaden_update.get("retry_count") or (fetch_attempt + 1))
                change_text = _describe_broaden_change(broaden_update)
                broaden_changes.append(change_text)
                yield _sse_event(
                    "step",
                    {
                        "id": f"broaden_{retry_num}",
                        "title": f"Broadening the search, retry {retry_num} of {MAX_BROADEN_RETRIES}",
                        "subtitle": f"Change: {change_text}",
                        "status": "done",
                    },
                )
                fetch_attempt = retry_num
                yield _sse_event(
                    "step",
                    {
                        "id": f"fetch_{fetch_attempt}",
                        "title": f"Fetching broadened postings (attempt {fetch_attempt + 1})",
                        "subtitle": None,
                        "status": "running",
                    },
                )

            elif "analyze" in chunk:
                yield _sse_event(
                    "step",
                    {"id": "analyze", "title": "Analyse postings", "subtitle": None, "status": "done"},
                )
                yield _sse_event(
                    "step",
                    {"id": "brief", "title": "Write the brief", "subtitle": None, "status": "running"},
                )

            elif "brief" in chunk:
                yield _sse_event(
                    "step",
                    {"id": "brief", "title": "Write the brief", "subtitle": None, "status": "done"},
                )

        if not interrupted:
            snapshot = graph.get_state(config)
            final_state = dict(snapshot.values or {}) if snapshot else {}
            complete_payload = _build_complete_payload(
                state=final_state,
                thread_id=thread_id,
                user_id=user_id,
                mock_mode=mock_mode,
                broaden_changes=broaden_changes,
            )
            yield _sse_event("complete", complete_payload)

    except Exception as exc:
        yield _sse_event("error", {"message": f"{type(exc).__name__}: {exc}"})


def create_app(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> FastAPI:
    """Create and configure the Talent Market Scout FastAPI web application."""
    load_dotenv()
    mem_store = store if store is not None else InMemoryStore()
    graph = build_graph(checkpointer=checkpointer, store=mem_store)

    application = FastAPI(
        title="Talent Market Scout",
        description="Minimalist LangGraph + Adzuna talent market intelligence interface.",
    )
    application.state.graph = graph
    application.state.store = mem_store

    if FRONTEND_DIR.exists():
        application.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="frontend")

    @application.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @application.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @application.get("/api/config")
    def get_config() -> JSONResponse:
        default_country = normalize_country_code(os.getenv("ADZUNA_DEFAULT_COUNTRY", "us"))
        mock_default = _env_mock_default()
        return JSONResponse(
            {
                "country_code": default_country,
                "country_label": _country_label(default_country),
                "mock_default": mock_default,
                "has_adzuna_keys": _has_adzuna_credentials(),
                "data_source_label": _format_data_source_label(default_country, mock_default),
                "min_postings_threshold": MIN_POSTINGS_THRESHOLD,
                "max_broaden_retries": MAX_BROADEN_RETRIES,
            }
        )

    @application.get("/api/preferences")
    def read_preferences(user_id: str = "default") -> JSONResponse:
        clean_uid = user_id.strip() or "default"
        prefs = get_user_preferences(mem_store, clean_uid)
        return JSONResponse({"user_id": clean_uid, "preferences": prefs.model_dump()})

    @application.put("/api/preferences")
    def update_preferences(req: PreferenceUpdateRequest) -> JSONResponse:
        clean_uid = (req.user_id or "default").strip() or "default"
        existing = get_user_preferences(mem_store, clean_uid)

        fields_set = req.model_fields_set
        if "preferred_currency" in fields_set:
            raw_cur = (req.preferred_currency or "").strip()
            if not raw_cur or raw_cur.lower() in {"auto", "native", "default", "none"}:
                existing.preferred_currency = None
            else:
                norm_cur = normalize_currency_code(raw_cur)
                if not norm_cur:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported currency '{req.preferred_currency}'.",
                    )
                existing.preferred_currency = norm_cur

        if "preferred_country" in fields_set:
            raw_ctry = (req.preferred_country or "").strip()
            existing.preferred_country = (
                normalize_country_code(raw_ctry) if raw_ctry else None
            )

        if "remote_only" in fields_set:
            existing.remote_only = req.remote_only

        save_user_preferences(mem_store, clean_uid, existing)
        return JSONResponse({"user_id": clean_uid, "preferences": existing.model_dump()})

    @application.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="Frontend template frontend/index.html is missing.")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @application.post("/api/runs")
    def start_run(req: RunStartRequest) -> StreamingResponse:
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query must not be empty.")

        use_mock = _env_mock_default() if req.mock_mode is None else bool(req.mock_mode)
        user_id = (req.user_id or "default").strip() or "default"
        thread_id = f"scout-{uuid.uuid4().hex[:8]}"
        initial_state: dict[str, Any] = {
            "raw_query": query,
            "clarification_attempts": 0,
            "mock_mode": use_mock,
            "trace": [],
        }
        return StreamingResponse(
            _stream_graph_execution(
                graph=graph,
                graph_input=initial_state,
                thread_id=thread_id,
                user_id=user_id,
                display_query=query,
                raw_query=query,
                mock_mode=use_mock,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, req: RunResumeRequest) -> StreamingResponse:
        answer = req.answer.strip()
        if not answer:
            raise HTTPException(status_code=400, detail="Clarification answer must not be empty.")

        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Run thread '{thread_id}' not found.")
        if not snapshot.tasks:
            raise HTTPException(
                status_code=400,
                detail=f"Run thread '{thread_id}' is not paused waiting for clarification.",
            )

        state_vals = dict(snapshot.values)
        snap_cfg = dict((snapshot.config or {}).get("configurable") or {})
        user_id = str(snap_cfg.get("user_id") or "default").strip() or "default"
        raw_query = str(state_vals.get("raw_query") or "")
        use_mock = bool(state_vals.get("mock_mode", _env_mock_default()))
        return StreamingResponse(
            _stream_graph_execution(
                graph=graph,
                graph_input=Command(resume=answer),
                thread_id=thread_id,
                user_id=user_id,
                display_query=answer,
                raw_query=raw_query,
                mock_mode=use_mock,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return application


app = create_app()


def main() -> None:
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
