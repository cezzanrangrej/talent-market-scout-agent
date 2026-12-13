"""Query intake parsing, domain guard, preference recall, and HITL clarify node."""

from __future__ import annotations

import re
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from src import llm as llm_client
from src.adzuna import COUNTRY_ALIASES, normalize_country_code
from src.analytics import normalize_currency_code
from src.config import get_default_country, get_max_results_per_query
from src.nodes.memory import (
    _extract_and_strip_currency_cue,
    _extract_user_id,
    get_user_preferences,
    save_user_preferences,
)
from src.state import AgentState, ParsedQuery, UserPreferences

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

BROAD_SINGLE_WORD_ROLES = {
    "engineer",
    "engineers",
    "developer",
    "developers",
    "manager",
    "managers",
    "analyst",
    "analysts",
    "designer",
    "designers",
    "architect",
    "architects",
    "specialist",
    "specialists",
    "consultant",
    "consultants",
    "lead",
    "leads",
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
    "hire",
    "recruit",
    "recruiting",
    "looking",
    "benchmark",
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
    "texas",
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

_DOMAIN_HIRING_WORDS = (
    GENERIC_ROLE_WORDS
    | BROAD_SINGLE_WORD_ROLES
    | {
        "hire",
        "recruit",
        "recruiter",
        "recruiting",
        "recruitment",
        "talent",
        "benchmark",
        "compensation",
        "pay",
        "remote",
        "freelance",
        "contract",
        "contractor",
        "intern",
        "internship",
        "software",
        "backend",
        "frontend",
        "fullstack",
        "ml",
        "ai",
        "data",
        "devops",
        "cloud",
        "platform",
        "sre",
        "qa",
        "security",
        "cybersecurity",
        "product",
        "ux",
        "ui",
        "mobile",
        "ios",
        "android",
        "embedded",
        "firmware",
        "systems",
        "compiler",
        "researcher",
        "scientist",
        "writer",
        "support",
        "operations",
        "ops",
        "finance",
        "marketing",
        "sales",
        "hr",
        "director",
        "vp",
        "coordinator",
        "administrator",
        "executive",
        "officer",
        "python",
        "java",
        "rust",
        "golang",
        "typescript",
        "react",
        "kubernetes",
        "aws",
        "sql",
        "pytorch",
        "llm",
        "genai",
        "sap",
        "salesforce",
    }
)

_ROLE_SUFFIX_RE = re.compile(
    r"\b[a-z]+(?:engineer|developer|scientist|analyst|architect|designer|manager|specialist|"
    r"consultant|recruiter|director|writer|technician|nurse|accountant|attorney|lawyer)s?\b",
    re.IGNORECASE,
)

_OFF_TOPIC_PATTERNS = (
    re.compile(
        r"^(?:hi|hello|hey|yo|sup|howdy|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye)[!.\s]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:how\s+are\s+(?:you|u|things)|how(?:'s|\s+is)\s+it\s+going|who\s+(?:are|made|built|created)\s+(?:you|this)|"
        r"(?:tell|talk)\s+me\s+(?:more\s+)?about\s+(?:you|yourself|your)|what\s+(?:can|do)\s+you\s+do|"
        r"what(?:'s|\s+is)\s+your\s+name)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:ok|okay|cool|nice|great|sure|no|nope|none|nothing|never\s*mind|nvm|idk|i\s+don'?t\s+know|"
        r"whatever|lol|haha|test|testing|help|help\s+me)[!.\s?]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:weather|forecast|temperature|joke|poem|story|recipe|cricket|football|movie|song|lyrics|translate)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:how|who|what|why|when|where|can|could|would|do|did|are|is|tell)\b.*\?$",
        re.IGNORECASE,
    ),
)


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


def _has_hiring_intent(text: str) -> bool:
    """Return True if text contains recognizable job-title, skill, or hiring-market terms."""
    tokens = {tok.lower() for tok in re.findall(r"[a-zA-Z0-9+#-]+", text)}
    if tokens & _DOMAIN_HIRING_WORDS:
        return True
    return bool(_ROLE_SUFFIX_RE.search(text))


def _detect_off_topic_reason(text: str) -> str | None:
    """Detect conversational, greeting, or non-hiring queries before calling search tools."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned or not re.search(r"[a-zA-Z0-9]", cleaned):
        return "No job role or hiring query was provided."
    if _has_hiring_intent(cleaned):
        return None
    for pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned):
            return (
                f"'{cleaned[:80]}' looks like general conversation rather than a job-market or hiring query."
            )
    return None


def _heuristic_parse_query(text: str, default_country: str = "us") -> ParsedQuery:
    """Deterministic fallback parser when running without an LLM key or in mock mode."""
    requested_currency, remember_pref, stripped_for_role = _extract_and_strip_currency_cue(text)
    cleaned = re.sub(r"\s+", " ", stripped_for_role or text).strip()
    lowered = cleaned.lower()

    country = _infer_country_from_text(cleaned, default_country=default_country)
    default_results = get_max_results_per_query()
    if requested_currency and not _has_hiring_intent(cleaned):
        return ParsedQuery(
            role="",
            country=country,
            max_days_old=30,
            results_per_query=max(5, min(50, default_results)),
            is_job_query=False,
            off_topic_reason=f"Saved preference: display currency set to {requested_currency}.",
            requested_currency=requested_currency,
            remember_preference=True,
        )

    off_topic_reason = _detect_off_topic_reason(cleaned)
    if off_topic_reason is not None:
        return ParsedQuery(
            role="",
            country=country,
            max_days_old=30,
            results_per_query=max(5, min(50, default_results)),
            is_job_query=False,
            off_topic_reason=off_topic_reason,
            requested_currency=requested_currency,
            remember_preference=remember_pref,
        )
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

    # Extract "in <Location>" pattern, or "<Role>, <Location>" comma pattern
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
    elif "," in cleaned:
        left, right = cleaned.split(",", 1)
        if left.strip() and right.strip():
            role_part = left.strip()
            location = right.strip(" ,.")

    # Strip boilerplate command phrases from role_part
    role_part = re.sub(
        r"^(?:please\s+)?(?:(?:i(?:'m|\s+am)?|we(?:'re|\s+are)?)\s+)?(?:looking\s+to\s+|want\s+to\s+|need\s+to\s+)?"
        r"(?:hire|recruit|scout|research|find|search|analyze|benchmark|check|look up|get|show)\s+(?:the\s+)?(?:market\s+for\s+|for\s+)?",
        "",
        role_part,
        flags=re.IGNORECASE,
    ).strip()
    role_part = re.sub(r"\bremote\b", "", role_part, flags=re.IGNORECASE).strip(" ,.-")
    role_part = re.sub(r"\s+", " ", role_part).strip()

    # Detect keywords in "with X, Y" or skills mentioned
    keywords: list[str] = []
    for kw in ("PyTorch", "Python", "LangGraph", "LLM", "Kubernetes", "AWS", "React", "TypeScript", "SQL", "Rust"):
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
    elif len(non_generic) == 1 and non_generic[0] in BROAD_SINGLE_WORD_ROLES:
        ambiguities.append(
            f"Role '{role_part}' is too broad without a specialization (e.g., Backend, ML, Data, Product)."
        )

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
        is_job_query=True,
        off_topic_reason=None,
        requested_currency=requested_currency,
        remember_preference=remember_pref,
    )


def _needs_clarification(parsed: ParsedQuery, attempts: int) -> bool:
    if not parsed.is_job_query:
        return False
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
    if len(meaningful) == 1 and meaningful[0] in BROAD_SINGLE_WORD_ROLES:
        if not parsed.ambiguity_reasons:
            parsed.ambiguity_reasons.append(
                f"Role '{role_clean}' is too broad without a specialization (e.g., Backend, ML, Data)."
            )
        return True
    if any(
        kw in reason.lower()
        for reason in parsed.ambiguity_reasons
        for kw in ("missing", "generic", "broad", "vague", "ambiguous")
    ):
        return True
    return False


def intake_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
    *,
    store: Optional[BaseStore] = None,
) -> dict[str, Any]:
    """Parse raw user query (+ any clarification) into ParsedQuery, load/save Store prefs."""
    raw_query = (state.get("raw_query") or "").strip()
    user_clarification = (state.get("user_clarification") or "").strip()
    attempts = int(state.get("clarification_attempts") or 0)
    mock_mode = bool(state.get("mock_mode", False))
    user_id = _extract_user_id(config)

    stored_prefs = get_user_preferences(store, user_id)
    if store is None and isinstance(state.get("user_preferences"), dict):
        stored_prefs = UserPreferences.model_validate(state["user_preferences"])

    default_country = stored_prefs.preferred_country or normalize_country_code(
        get_default_country()
    )

    combined_query = raw_query
    if user_clarification:
        combined_query = f"{raw_query}\nClarification from user: {user_clarification}".strip()

    intake_source = "heuristic"
    llm = llm_client._get_llm(mock_mode=mock_mode)
    if llm is not None:
        fallback_llm = llm_client._get_fallback_llm(llm, mock_mode=mock_mode)
        system_prompt = (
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
        try:
            parsed, intake_source = llm_client._invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: llm_client._build_structured_runnable(
                    candidate, ParsedQuery
                ),
                messages=[
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=combined_query),
                ],
            )
            parsed.country = normalize_country_code(parsed.country, default=default_country)
        except Exception as exc:
            intake_source = f"fallback({type(exc).__name__}: {str(exc)[:80]})"
            heuristic_input = user_clarification or combined_query
            parsed = _heuristic_parse_query(heuristic_input, default_country=default_country)
    else:
        if user_clarification:
            clar_parsed = _heuristic_parse_query(user_clarification, default_country=default_country)
            if not clar_parsed.is_job_query:
                parsed = clar_parsed
            elif clar_parsed.role:
                base_parsed = _heuristic_parse_query(raw_query, default_country=default_country)
                if not clar_parsed.location and base_parsed.location:
                    clar_parsed.location = base_parsed.location
                    clar_parsed.country = base_parsed.country
                if not clar_parsed.requested_currency and base_parsed.requested_currency:
                    clar_parsed.requested_currency = base_parsed.requested_currency
                    clar_parsed.remember_preference = base_parsed.remember_preference
                parsed = clar_parsed
            else:
                parsed = _heuristic_parse_query(raw_query, default_country=default_country)
        else:
            parsed = _heuristic_parse_query(combined_query, default_country=default_country)

    # Deterministic currency preference & domain-guard backstop
    latest_text = user_clarification if user_clarification else raw_query
    cue_currency, cue_remember, stripped_latest = _extract_and_strip_currency_cue(latest_text)
    if cue_currency and not parsed.requested_currency:
        parsed.requested_currency = cue_currency
        parsed.remember_preference = parsed.remember_preference or cue_remember

    # Persist currency preference to LangGraph Store if expressed in this run
    memory_trace = "none"
    req_currency = normalize_currency_code(parsed.requested_currency)
    if req_currency:
        stored_prefs.preferred_currency = req_currency
        save_user_preferences(store, user_id, stored_prefs)
        memory_trace = f"saved preferred_currency='{req_currency}' (user={user_id})"
    elif stored_prefs.preferred_currency:
        memory_trace = f"loaded preferred_currency='{stored_prefs.preferred_currency}' (user={user_id})"

    if stored_prefs.remote_only and not parsed.remote_only:
        parsed.remote_only = True

    # Preference-only directives (e.g. "Set my currency to USD") update Store without searching Adzuna
    if req_currency and not parsed.role.strip() and not _has_hiring_intent(stripped_latest):
        parsed.is_job_query = False
        parsed.off_topic_reason = f"Saved preference: display currency set to {req_currency}."
    else:
        heuristic_off_topic = _detect_off_topic_reason(stripped_latest or latest_text)
        if heuristic_off_topic is not None:
            parsed.is_job_query = False
            parsed.off_topic_reason = parsed.off_topic_reason or heuristic_off_topic
            parsed.role = ""

    if not parsed.is_job_query:
        parsed.role = ""
        parsed.off_topic_reason = (
            parsed.off_topic_reason
            or "Input does not appear to be a job-market or hiring request."
        )
    elif attempts >= 1 and not parsed.role.strip():
        if _has_hiring_intent(latest_text) or parsed.location or _has_hiring_intent(raw_query):
            parsed.role = "Software Engineer"
            parsed.ambiguity_reasons = []
        else:
            parsed.is_job_query = False
            parsed.off_topic_reason = (
                f"Clarification '{latest_text[:80]}' did not specify a target job title or hiring domain."
            )

    out_of_scope = not parsed.is_job_query
    ask_clarification = False if out_of_scope else _needs_clarification(parsed, attempts=attempts)
    trace_msg = (
        f"intake: role='{parsed.role}', location='{parsed.location}', "
        f"country='{parsed.country}', out_of_scope={out_of_scope}, "
        f"needs_clarification={ask_clarification}, memory={memory_trace} [source={intake_source}]"
    )

    updates: dict[str, Any] = {
        "parsed_query": parsed.model_dump(),
        "user_preferences": stored_prefs.model_dump(),
        "out_of_scope": out_of_scope,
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
        "Could you clarify the target job title or specialization you want to benchmark "
        "(and optionally city/country, seniority, or remote preference)? "
        f"[Reason: {'; '.join(reasons)}]"
    )

    answer = interrupt(
        {
            "question": question,
            "ambiguity_reasons": reasons,
            "parsed_role": parsed.role,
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
