"""Streamlit web interface for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.adzuna import normalize_country_code
from src.config import (
    MAX_BROADEN_RETRIES,
    get_default_country,
    get_min_postings_threshold,
    get_openai_api_key,
    has_adzuna_credentials,
    is_placeholder,
)
from src.graph import build_graph
from src.nodes import get_user_preferences, save_user_preferences
from src.nodes.narrative import _fmt_money

CURRENCY_OPTIONS = ["", "INR", "USD", "GBP", "EUR", "CAD", "AUD", "SGD"]

EXAMPLE_QUERIES = [
    "ML engineers in Hyderabad",
    "Hire developers",
    "Senior Backend Engineer",
]


def _bootstrap_env() -> None:
    """Load local .env and bridge Streamlit Cloud st.secrets into os.environ."""
    load_dotenv()
    secret_keys = (
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_FALLBACK_MODEL",
        "OPENAI_FALLBACK_API_KEY",
        "OPENAI_FALLBACK_BASE_URL",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "ADZUNA_DEFAULT_COUNTRY",
        "SCOUT_MIN_POSTINGS",
        "SCOUT_MAX_RESULTS_PER_QUERY",
    )
    try:
        secrets = st.secrets
        for key in secret_keys:
            if key in secrets and not os.getenv(key) and str(secrets[key]).strip():
                os.environ[key] = str(secrets[key]).strip()
    except Exception:
        # Local runs without .streamlit/secrets.toml safely fall back to .env/environ
        pass


@st.cache_resource
def get_runtime() -> tuple[Any, InMemorySaver, InMemoryStore]:
    """Create a single cached LangGraph instance with InMemorySaver and InMemoryStore."""
    checkpointer = InMemorySaver()
    store = InMemoryStore()
    graph = build_graph(checkpointer=checkpointer, store=store)
    return graph, checkpointer, store


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "user_id": "default",
        "active_thread_id": None,
        "pending_interrupt": None,
        "last_result": None,
        "run_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _format_clarification_copy(payload: dict[str, Any], raw_query: str) -> tuple[str, str]:
    """Produce concise clarification prompt copy from an interrupt payload."""
    question = str(payload.get("question") or "").strip()
    reasons = [str(r) for r in (payload.get("ambiguity_reasons") or []) if r]
    parsed_role = str(payload.get("parsed_role") or "").strip()

    has_role_issue = any(
        word in reason.lower()
        for reason in reasons
        for word in ("broad", "role", "title", "generic", "specialization")
    )
    if parsed_role and not has_role_issue and any(
        "location" in r.lower() or "country" in r.lower() for r in reasons
    ):
        return f"Where are you hiring for {parsed_role}?", reasons[0]
    if parsed_role and len(parsed_role.split()) <= 2:
        word = parsed_role.split()[-1].lower()
        singular = word[:-1] if word.endswith("s") and len(word) > 3 and not word.endswith("ss") else word
        return (
            f"Which kind of {singular}, and where?",
            f'"{parsed_role.capitalize()}" covers very different markets, so a search now would mix them together.',
        )
    if raw_query.strip():
        return (
            "What specific role and location should we benchmark?",
            reasons[0] if reasons else question or "Please provide a specific role and city or country.",
        )
    return "Which role and location should we scout?", question or "Please specify a job title and location."


def _describe_broaden(broaden_update: dict[str, Any]) -> str:
    retry_num = int(broaden_update.get("retry_count") or 1)
    effective_loc = str(broaden_update.get("effective_location") or "").strip()
    queries = (broaden_update.get("search_plan") or {}).get("queries") or []
    first_q = queries[0] if queries else {}
    what = str(first_q.get("what") or "").strip()
    max_days = int(first_q.get("max_days_old") or 90)
    if retry_num <= 1:
        return (
            f"Relaxed role seniority to '{what}' and expanded lookback to {max_days} days"
            if what
            else f"Relaxed seniority filter and expanded lookback window to {max_days} days"
        )
    if effective_loc:
        clean_loc = re.sub(r"\s*\(broadened from [^)]+\)", "", effective_loc).strip()
        return f"Widened location scope to {clean_loc} across {max_days} days"
    return f"Widened geographic scope to country-wide across {max_days} days"


def _execute_graph(
    *,
    graph: Any,
    graph_input: dict[str, Any] | Command,
    thread_id: str,
    user_id: str,
    raw_query: str,
) -> None:
    """Stream graph node updates inside st.status and handle HITL interrupts or completion."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    min_postings = get_min_postings_threshold()
    broaden_notes: list[str] = []
    interrupted_payload: dict[str, Any] | None = None

    st.session_state.run_error = None
    with st.status("Running Talent Market Scout...", expanded=True) as status:
        try:
            for chunk in graph.stream(graph_input, config=config, stream_mode="updates"):
                if "__interrupt__" in chunk:
                    items = chunk["__interrupt__"]
                    raw_val = items[0].value if items else {}
                    interrupted_payload = (
                        dict(raw_val) if isinstance(raw_val, dict) else {"question": str(raw_val)}
                    )
                    status.write("Clarification needed before searching Adzuna.")
                    status.update(label="Paused — waiting for your clarification", state="complete")
                    break

                if "intake" in chunk:
                    upd = chunk["intake"] or {}
                    pq = upd.get("parsed_query") or {}
                    if upd.get("out_of_scope"):
                        status.write(f"Domain guard: {pq.get('off_topic_reason') or 'Outside scope'}")
                    elif not upd.get("needs_clarification"):
                        loc = pq.get("location") or (pq.get("country") or "").upper()
                        status.write(f"Parsed query: {pq.get('role')} ({loc})")
                elif "reject" in chunk:
                    status.write("Stopped before job search.")
                elif "plan" in chunk:
                    queries = ((chunk["plan"] or {}).get("search_plan") or {}).get("queries") or []
                    status.write(f"Planned {len(queries)} Adzuna search queries.")
                elif "fetch" in chunk:
                    upd = chunk["fetch"] or {}
                    deduped = len(upd.get("deduped_jobs") or [])
                    errs = upd.get("fetch_errors") or []
                    if upd.get("fatal_error") and errs:
                        status.write(f"Fetch stopped on credential/config error: {errs[0]}")
                    elif deduped < min_postings:
                        status.write(
                            f"Fetched {deduped} unique postings (below minimum {min_postings})."
                        )
                    else:
                        status.write(f"Fetched {deduped} unique postings.")
                elif "broaden" in chunk:
                    upd = chunk["broaden"] or {}
                    retry_num = int(upd.get("retry_count") or 1)
                    note = _describe_broaden(upd)
                    broaden_notes.append(note)
                    status.write(f"Broadening retry {retry_num}/{MAX_BROADEN_RETRIES}: {note}")
                elif "analyze" in chunk:
                    status.write("Computed deterministic salary, volume, skills, and confidence metrics.")
                elif "brief" in chunk:
                    status.write("Synthesized final MarketBrief JSON & Markdown.")

            if interrupted_payload is not None:
                st.session_state.pending_interrupt = {
                    "thread_id": thread_id,
                    "raw_query": raw_query,
                    "payload": interrupted_payload,
                }
                st.session_state.last_result = None
                return

            snapshot = graph.get_state(config)
            final_state = dict(snapshot.values or {}) if snapshot else {}
            final_state["_thread_id"] = thread_id
            final_state["_broaden_summary"] = "; ".join(broaden_notes)
            prefs_dict = final_state.get("user_preferences") or {}
            st.session_state["_sync_currency"] = prefs_dict.get("preferred_currency") or ""
            st.session_state.pending_interrupt = None
            st.session_state.last_result = final_state
            status.update(label="Market brief ready", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Run failed", state="error")
            st.session_state.run_error = f"{type(exc).__name__}: {exc}"


def _on_currency_change(store: InMemoryStore) -> None:
    """Persist manual sidebar currency changes into LangGraph Store."""
    uid = st.session_state.get("user_id") or "default"
    selected = st.session_state.get("sidebar_currency") or ""
    prefs = get_user_preferences(store, uid)
    prefs.preferred_currency = selected or None
    save_user_preferences(store, uid, prefs)


def _render_sidebar(store: InMemoryStore) -> None:
    with st.sidebar:
        st.subheader("Settings & Memory")
        default_country = normalize_country_code(get_default_country()).upper()
        adzuna_ok = has_adzuna_credentials()
        openai_ok = not is_placeholder(get_openai_api_key())

        st.caption(f"Data source: Adzuna ({default_country}) · Live mode")
        st.caption(
            f"Adzuna keys: {'configured' if adzuna_ok else 'missing'} | "
            f"OpenAI key: {'configured' if openai_ok else 'heuristic fallback'}"
        )

        prev_uid = st.session_state.user_id
        user_id_val = st.text_input(
            "User ID (Store namespace)",
            value=prev_uid,
            key="sidebar_user_id",
        ).strip() or "default"
        st.session_state.user_id = user_id_val

        prefs = get_user_preferences(store, user_id_val)
        current_cur = prefs.preferred_currency or ""
        if current_cur not in CURRENCY_OPTIONS:
            current_cur = ""

        if "_sync_currency" in st.session_state:
            synced = st.session_state.pop("_sync_currency")
            st.session_state["sidebar_currency"] = synced if synced in CURRENCY_OPTIONS else ""
        elif user_id_val != prev_uid or "sidebar_currency" not in st.session_state:
            st.session_state["sidebar_currency"] = current_cur

        st.selectbox(
            "Preferred display currency",
            options=CURRENCY_OPTIONS,
            format_func=lambda c: "Auto (Native currency)" if not c else c,
            key="sidebar_currency",
            on_change=_on_currency_change,
            args=(store,),
        )

        if st.button("New search", key="sidebar_new_search"):
            st.session_state.active_thread_id = None
            st.session_state.pending_interrupt = None
            st.session_state.last_result = None
            st.session_state.run_error = None
            st.rerun()


def _render_brief(result: dict[str, Any]) -> None:
    parsed = result.get("parsed_query") or {}
    analytics = result.get("analytics") or {}
    salary = analytics.get("salary") or {}
    volume = analytics.get("volume") or {}
    confidence = analytics.get("confidence") or {}
    brief = result.get("brief_structured") or {}
    brief_json = result.get("brief_json") or {}
    brief_md = result.get("brief_markdown") or ""
    sample_postings = analytics.get("sample_postings") or []
    fetch_errors = result.get("fetch_errors") or []

    is_out_of_scope = bool(result.get("out_of_scope"))
    is_pref_update = bool(brief_json.get("preference_updated"))

    if is_pref_update:
        st.subheader("Preferences updated")
        st.info(brief_json.get("off_topic_reason") or "Preference saved in LangGraph Store.")
    elif is_out_of_scope:
        st.subheader("Not a hiring query")
        reason = brief_json.get("off_topic_reason") or parsed.get("off_topic_reason") or "Outside domain."
        st.warning(f"Out of scope: {reason} No job-board search was executed.")
    else:
        role = parsed.get("role") or "Target Role"
        eff_loc = result.get("effective_location") or parsed.get("location") or (parsed.get("country") or "US").upper()
        st.subheader(f"{role} — {eff_loc}")

    retry_count = int(result.get("retry_count") or 0)
    if retry_count > 0 and not is_out_of_scope:
        summary = result.get("_broaden_summary") or result.get("effective_location") or ""
        st.warning(f"Search broadened {retry_count} time(s): {summary}")

    if fetch_errors:
        st.error(f"Data fetch notice: {fetch_errors[0]}")

    if not is_out_of_scope:
        deduped_count = int(volume.get("deduped_count") or 0)
        total_api = int(volume.get("total_api_count") or 0)
        with_sal = int(salary.get("total_with_salary") or 0)
        cur = salary.get("currency") or "USD"
        median_val = salary.get("median")
        top_companies = volume.get("top_companies") or []

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Postings analysed",
                f"{deduped_count:,}",
                f"of {total_api:,} Adzuna listings",
            )
        with col2:
            median_disp = _fmt_money(median_val, cur) if median_val is not None else "Withheld"
            fx_note = f" (from {salary['native_currency']})" if salary.get("native_currency") else ""
            st.metric(
                "Median salary",
                median_disp,
                f"{with_sal}/{deduped_count} priced{fx_note}",
            )
        with col3:
            top_co = top_companies[0] if top_companies else None
            st.metric(
                "Top hiring company",
                top_co.get("name") if top_co else "—",
                f"{top_co.get('count', 0)} posting(s)" if top_co else "No breakdown",
            )

    st.markdown("### Executive Summary")
    st.write(brief.get("executive_summary") or "No summary generated.")

    if is_out_of_scope:
        actions = brief.get("recommended_actions") or []
        if actions:
            st.markdown("### Try Asking For")
            for act in actions:
                st.markdown(f"- {act}")
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("### Compensation Insights")
            for item in brief.get("compensation_insights") or []:
                st.markdown(f"- {item}")
        with c_right:
            st.markdown("### Demand & Hiring Signals")
            for item in brief.get("demand_and_hiring_signals") or []:
                st.markdown(f"- {item}")

        top_skills = (volume.get("top_skills") or [])[:8]
        st.markdown("### Top Extracted Skills")
        if top_skills:
            st.table(
                [
                    {
                        "Skill": sk["name"],
                        "Mentions": sk["count"],
                        "Share": f"{sk['share']:.1%}",
                    }
                    for sk in top_skills
                ]
            )
        else:
            st.caption("No recurring technical skills extracted from listing snippets.")

        st.markdown("### Sample Cited Postings")
        if sample_postings:
            sample_cur = salary.get("native_currency") or salary.get("currency") or "USD"
            for post in sample_postings[:5]:
                title = post.get("title") or "Role"
                company = post.get("company") or "Unknown"
                loc = post.get("location") or "Unspecified"
                s_min = _fmt_money(post.get("salary_min"), sample_cur)
                s_max = _fmt_money(post.get("salary_max"), sample_cur)
                comp = (
                    f"{s_min}–{s_max}"
                    if post.get("salary_min") or post.get("salary_max")
                    else "Not disclosed"
                )
                pred_tag = " (predicted)" if post.get("salary_is_predicted") else ""
                url = str(post.get("redirect_url") or "").strip()
                label = f"[{title}]({url})" if url.startswith(("https://", "http://")) else f"**{title}**"
                st.markdown(f"- {label} — {company} ({loc}) | Salary: {comp}{pred_tag}")
        else:
            st.caption("No source postings matched this query.")

        st.markdown("### Caveats & Data Confidence")
        conf_level = str(confidence.get("level") or "low").upper()
        conf_score = float(confidence.get("score") or 0.0)
        st.markdown(f"- **Sample confidence:** `{conf_level} ({conf_score:.2f}/1.00)`")
        for warn in confidence.get("warnings") or []:
            st.markdown(f"- {warn}")
        for caveat in brief.get("caveats_and_confidence") or []:
            st.markdown(f"- {caveat}")

    # Downloads & Trace
    slug = re.sub(r"[^a-z0-9]+", "_", (result.get("raw_query") or "market_brief").lower()).strip("_") or "market_brief"
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download JSON",
            data=json.dumps(brief_json, indent=2),
            file_name=f"{slug}.json",
            mime="application/json",
            key="download_json_btn",
        )
    with d2:
        st.download_button(
            "Download Markdown",
            data=brief_md,
            file_name=f"{slug}.md",
            mime="text/markdown",
            key="download_md_btn",
        )

    with st.expander("Full brief recommendations & LangGraph trace"):
        st.caption(
            f"Thread: `{result.get('_thread_id', '')}` | "
            f"Outlook: `{brief.get('hiring_outlook', 'N/A')}` | "
            f"Effective location: `{result.get('effective_location') or 'N/A'}`"
        )
        for act in brief.get("recommended_actions") or []:
            st.markdown(f"- {act}")
        st.markdown("**Execution trace**")
        for step in result.get("trace") or []:
            st.code(step, language=None)


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout",
        page_icon="🔎",
        layout="centered",
    )
    _bootstrap_env()
    _init_session_state()
    graph, _, store = get_runtime()

    _render_sidebar(store)

    st.title("Talent Market Scout")
    st.caption(
        "Describe a role and location in plain English. Deterministic Python calculates the benchmarks; "
        "if key details are missing, the scout pauses and asks."
    )

    # Pending HITL clarification screen
    pending = st.session_state.pending_interrupt
    if pending:
        payload = pending.get("payload") or {}
        raw_q = pending.get("raw_query") or ""
        headline, detail = _format_clarification_copy(payload, raw_query=raw_q)

        st.info(f"Original request: **{raw_q}**")
        st.warning(f"**PAUSED · WAITING FOR YOU**\n\n### {headline}\n{detail}")
        st.caption(f"Thread `{pending['thread_id']}` — your answer resumes this exact run.")

        with st.form("clarify_form"):
            answer = st.text_input(
                "Your clarification",
                placeholder="e.g. Backend developers in Pune",
                key="clarify_input",
            )
            c1, c2 = st.columns(2)
            with c1:
                continue_clicked = st.form_submit_button("Continue run", type="primary")
            with c2:
                cancel_clicked = st.form_submit_button("Start over")

        if cancel_clicked:
            st.session_state.pending_interrupt = None
            st.session_state.active_thread_id = None
            st.rerun()
        elif continue_clicked:
            clean_ans = answer.strip()
            if not clean_ans:
                st.error("Please enter a clarification before continuing.")
            else:
                _execute_graph(
                    graph=graph,
                    graph_input=Command(resume=clean_ans),
                    thread_id=pending["thread_id"],
                    user_id=st.session_state.user_id,
                    raw_query=raw_q,
                )
                st.rerun()
        return

    # Intake query form
    with st.form("intake_form"):
        query_text = st.text_area(
            "What role are you hiring for?",
            height=90,
            placeholder="e.g. Senior Backend Engineer in Bengaluru",
            key="query_box",
        )
        submitted = st.form_submit_button("Scout the market", type="primary")

    st.caption("Quick examples:")
    ex_cols = st.columns(len(EXAMPLE_QUERIES))
    chosen_example: str | None = None
    for idx, ex in enumerate(EXAMPLE_QUERIES):
        with ex_cols[idx]:
            if st.button(ex, key=f"example_btn_{idx}"):
                chosen_example = ex

    active_query = chosen_example or (query_text.strip() if submitted else "")
    if submitted and not query_text.strip():
        st.error("Please describe the role and location you want to scout.")
    elif active_query:
        thread_id = f"st-{uuid.uuid4().hex[:8]}"
        st.session_state.active_thread_id = thread_id
        _execute_graph(
            graph=graph,
            graph_input={
                "raw_query": active_query,
                "clarification_attempts": 0,
                "trace": [],
            },
            thread_id=thread_id,
            user_id=st.session_state.user_id,
            raw_query=active_query,
        )
        st.rerun()

    if st.session_state.run_error:
        st.error(st.session_state.run_error)
    elif st.session_state.last_result:
        _render_brief(st.session_state.last_result)


if __name__ == "__main__":
    main()
