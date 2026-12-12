"""LangGraph node implementations: intake, clarify, plan, fetch, broaden, analyze, brief."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from openai import (
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
)
from pydantic import BaseModel

from src.analytics import (
    MIN_SALARY_SAMPLE_FOR_MEDIAN,
    normalize_currency_code,
    run_market_analytics,
)
from src.state import (
    AgentState,
    ConfidenceAssessment,
    MarketAnalytics,
    MarketBrief,
    ParsedQuery,
    SalaryStats,
    SearchPlan,
    SearchQuerySpec,
    UserPreferences,
    VolumeMetrics,
)
from src.tools import (
    COUNTRY_ALIASES,
    COUNTRY_CURRENCY,
    AdzunaConfigError,
    dedupe_jobs,
    fetch_adzuna_jobs,
    normalize_country_code,
    search_adzuna_jobs,
)

_DEFAULT_FETCH_ADZUNA_JOBS = fetch_adzuna_jobs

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

SENIORITY_PREFIX_RE = re.compile(
    r"^\s*(?:senior|sr\.?|staff|lead|principal|junior|jr\.?|mid[-\s]?level)\s+",
    re.IGNORECASE,
)

US_STATE_NAMES = {
    "TX": "Texas",
    "CA": "California",
    "NY": "New York",
    "WA": "Washington",
    "MA": "Massachusetts",
    "IL": "Illinois",
    "CO": "Colorado",
    "GA": "Georgia",
    "FL": "Florida",
}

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


DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_FALLBACK_LLM_MODEL = "gpt-4o"
_DISABLED_FALLBACK_VALUES = {"none", "off", "false", "disabled", "0"}
_NON_RETRYABLE_LLM_ERRORS = (
    AuthenticationError,
    PermissionDeniedError,
    NotFoundError,
    BadRequestError,
)
_LLM_RETRY_EXPONENTIAL_JITTER = {"multiplier": 0.2, "max": 2.0, "jitter": 0.2}
_T = TypeVar("_T")


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or "placeholder" in lowered


def _model_label(llm: Any) -> str:
    return str(getattr(llm, "model_name", None) or getattr(llm, "model", None) or "llm")


def _is_retryable_llm_error(exc: BaseException) -> bool:
    """Retry malformed outputs and transient failures; fail fast on auth/model errors."""
    return not isinstance(exc, _NON_RETRYABLE_LLM_ERRORS)


def _resolve_fallback_model_name(primary_model: str) -> str | None:
    """Pick a distinct fallback OpenAI model name unless explicitly disabled."""
    raw_fallback = os.getenv("OPENAI_FALLBACK_MODEL") or os.getenv("LLM_FALLBACK_MODEL") or ""
    cleaned = raw_fallback.strip()
    if cleaned.lower() in _DISABLED_FALLBACK_VALUES:
        return None
    if cleaned and not _is_placeholder(cleaned):
        candidate = cleaned
    else:
        candidate = DEFAULT_FALLBACK_LLM_MODEL if primary_model == DEFAULT_LLM_MODEL else DEFAULT_LLM_MODEL
    if candidate == primary_model:
        return None
    return candidate


def _get_llm(mock_mode: bool = False) -> ChatOpenAI | None:
    """Return configured ChatOpenAI client unless mock_mode is active or key is absent."""
    if mock_mode:
        return None
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if _is_placeholder(api_key):
        return None
    model = (
        os.getenv("OPENAI_MODEL")
        or os.getenv("LLM_MODEL")
        or DEFAULT_LLM_MODEL
    ).strip()
    return ChatOpenAI(model=model, max_retries=2)


def _get_fallback_llm(primary_llm: Any, mock_mode: bool = False) -> ChatOpenAI | None:
    """Return secondary ChatOpenAI fallback client when configured and distinct from primary."""
    if mock_mode or primary_llm is None or not isinstance(primary_llm, ChatOpenAI):
        return None
    api_key = (os.getenv("OPENAI_FALLBACK_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if _is_placeholder(api_key):
        return None
    fallback_model = _resolve_fallback_model_name(_model_label(primary_llm))
    if not fallback_model:
        return None

    kwargs: dict[str, Any] = {"model": fallback_model, "max_retries": 2}
    explicit_key = os.getenv("OPENAI_FALLBACK_API_KEY", "").strip()
    if explicit_key and not _is_placeholder(explicit_key):
        kwargs["api_key"] = explicit_key
    explicit_base_url = os.getenv("OPENAI_FALLBACK_BASE_URL", "").strip()
    if explicit_base_url and not _is_placeholder(explicit_base_url):
        kwargs["base_url"] = explicit_base_url
    return ChatOpenAI(**kwargs)


def _build_structured_runnable(
    llm: Any,
    schema: type[BaseModel],
    validator: Callable[[Any], None] | None = None,
) -> Runnable[Any, Any]:
    """Wrap structured output with strict Pydantic coercion and optional semantic validation."""

    def _coerce_and_validate(out: Any) -> BaseModel:
        if isinstance(out, schema):
            parsed_obj = out
        elif isinstance(out, dict):
            valid_keys = set(schema.model_fields)
            if not out or not valid_keys.intersection(out) or (set(out) - valid_keys):
                raise ValueError(
                    f"Model returned invalid {schema.__name__} dict keys: {sorted(out.keys())}."
                )
            parsed_obj = schema.model_validate(out)
        else:
            raise ValueError(
                f"Model returned invalid {schema.__name__} output ({type(out).__name__})."
            )
        if validator is not None:
            validator(parsed_obj)
        return parsed_obj

    return llm.with_structured_output(schema) | RunnableLambda(_coerce_and_validate)


def _invoke_with_retries_and_fallback(
    *,
    primary_llm: Any,
    fallback_llm: Any | None,
    build_runnable: Callable[[Any], Runnable[Any, _T]],
    messages: list[Any],
    tag_suffix: str = "",
    stop_after_attempt: int = 2,
) -> tuple[_T, str]:
    """Invoke a model runnable with retries on malformed output and an optional fallback model."""
    suffix = f", {tag_suffix}" if tag_suffix else ""
    primary_tag = f"llm({_model_label(primary_llm)}{suffix})"

    def _with_resilience(candidate_llm: Any, source_tag: str) -> Runnable[Any, tuple[_T, str]]:
        retried = build_runnable(candidate_llm).with_retry(
            retry_if_exception_type=_is_retryable_llm_error,
            exponential_jitter_params=_LLM_RETRY_EXPONENTIAL_JITTER,
            stop_after_attempt=stop_after_attempt,
        )
        return retried | RunnableLambda(lambda out, tag=source_tag: (out, tag))

    chain = _with_resilience(primary_llm, primary_tag)
    if fallback_llm is not None:
        fallback_tag = f"fallback-llm({_model_label(fallback_llm)}{suffix})"
        chain = chain.with_fallbacks([_with_resilience(fallback_llm, fallback_tag)])
    return chain.invoke(messages)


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


USER_PREFS_NAMESPACE_PREFIX = "users"
USER_PREFS_KEY = "preferences"

_CURRENCY_TOKEN_PATTERN = (
    r"(?:usd|inr|gbp|eur|cad|aud|sgd|chf|nzd|brl|mxn|pln|zar|"
    r"us\s+dollars?|dollars?|rupees?|euros?|pounds?|sterling)"
)
_CURRENCY_CUE_PATTERNS = (
    re.compile(
        rf"(?:,?\s*(?:and\s+)?(?:please\s+)?)?(?:(?:show|display|report|convert|give)(?:\s+all)?(?:\s+salaries|\s+pay|\s+compensation)?\s+)?"
        rf"(?:in|using|to)\s+({_CURRENCY_TOKEN_PATTERN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:,?\s*(?:and\s+)?(?:i\s+)?)?(?:(?:always|please)\s+)?"
        rf"(?:remember(?:\s+(?:that|to))?(?:\s+i)?(?:\s+prefer|\s+use|\s+want)?\s+|"
        rf"prefer(?:red)?(?:\s+currency)?(?:\s+is|\s+as|\s+to)?\s+|"
        rf"set(?:\s+my)?(?:\s+default|\s+preferred)?\s+currency(?:\s+to|\s+as)?\s+|"
        rf"currency(?:\s*(?:to|as|is|:|=))?\s+)({_CURRENCY_TOKEN_PATTERN})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\(\s*({_CURRENCY_TOKEN_PATTERN})\s*\)", re.IGNORECASE),
)
_PREF_MEMORY_VERB_RE = re.compile(
    r"\b(?:remember|prefer|preferred|always|default|set(?:\s+my)?\s+currency)\b",
    re.IGNORECASE,
)


def _extract_user_id(config: RunnableConfig | None) -> str:
    cfg = (config or {}).get("configurable") or {}
    raw = str(cfg.get("user_id") or "default").strip()
    return raw or "default"


def get_user_preferences(store: BaseStore | None, user_id: str) -> UserPreferences:
    """Load persisted UserPreferences from LangGraph Store for a user namespace."""
    if store is None:
        return UserPreferences()
    item = store.get((USER_PREFS_NAMESPACE_PREFIX, user_id or "default"), USER_PREFS_KEY)
    if item is None or not isinstance(item.value, dict):
        return UserPreferences()
    try:
        return UserPreferences.model_validate(item.value)
    except Exception:
        return UserPreferences()


def save_user_preferences(
    store: BaseStore | None,
    user_id: str,
    prefs: UserPreferences,
) -> None:
    """Persist UserPreferences into LangGraph Store for cross-run recall."""
    if store is None:
        return
    store.put(
        (USER_PREFS_NAMESPACE_PREFIX, user_id or "default"),
        USER_PREFS_KEY,
        prefs.model_dump(),
    )


def _extract_and_strip_currency_cue(text: str) -> tuple[str | None, bool, str]:
    """Detect explicit currency preferences in user text and strip them from role/location text."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return None, False, ""

    matched_currency: str | None = None
    stripped = cleaned
    for pattern in _CURRENCY_CUE_PATTERNS:
        m = pattern.search(stripped)
        if m:
            candidate = normalize_currency_code(m.group(1))
            if candidate:
                matched_currency = candidate
                stripped = (stripped[: m.start()] + " " + stripped[m.end() :]).strip(" ,.;:-")
    stripped = re.sub(r"\s+", " ", stripped).strip()
    remember_flag = bool(matched_currency and (_PREF_MEMORY_VERB_RE.search(cleaned) or True))
    return matched_currency, remember_flag, stripped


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
    default_results = int(os.getenv("SCOUT_MAX_RESULTS_PER_QUERY", "50") or "50")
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
        os.getenv("ADZUNA_DEFAULT_COUNTRY", "us")
    )

    combined_query = raw_query
    if user_clarification:
        combined_query = f"{raw_query}\nClarification from user: {user_clarification}".strip()

    intake_source = "heuristic"
    llm = _get_llm(mock_mode=mock_mode)
    if llm is not None:
        fallback_llm = _get_fallback_llm(llm, mock_mode=mock_mode)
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
            parsed, intake_source = _invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: _build_structured_runnable(candidate, ParsedQuery),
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


def reject_node(state: AgentState) -> dict[str, Any]:
    """Terminate out-of-scope or preference-only inputs cleanly without calling job search APIs."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    prefs = UserPreferences.model_validate(state.get("user_preferences") or {})
    raw_query = (state.get("raw_query") or "").strip()
    user_clarification = (state.get("user_clarification") or "").strip()
    mock_mode = bool(state.get("mock_mode", False))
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
        "mode": "mock" if mock_mode else "live",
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
    llm = _get_llm(mock_mode=mock_mode)

    if llm is not None:
        fallback_llm = _get_fallback_llm(llm, mock_mode=mock_mode)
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
            plan, plan_source = _invoke_with_retries_and_fallback(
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


def fetch_node(state: AgentState) -> dict[str, Any]:
    """Execute planned Adzuna queries via search_adzuna_jobs @tool with retry and cumulative deduplication."""
    plan = SearchPlan.model_validate(state.get("search_plan") or {})
    mock_mode = bool(state.get("mock_mode", False))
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
                        "mock_mode": mock_mode,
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
                    mock_mode=mock_mode,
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
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    retry_count = int(state.get("retry_count") or 0) + 1

    base_role = parsed.role.strip() or "Software Engineer"
    relaxed_role = SENIORITY_PREFIX_RE.sub("", base_role).strip() or base_role
    per_page = 50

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
        target_label = where_query or f"{parsed.country.upper()} (Country-wide)"
        effective_loc = f"{target_label} (broadened from {parsed.location})"
    else:
        effective_loc = where_query or parsed.location or f"{parsed.country.upper()} (Country-wide)"

    broadened_plan = SearchPlan(
        rationale=f"Broadened search after sparse initial sample ({strategy}).",
        queries=[
            SearchQuerySpec(
                label=label,
                country=parsed.country,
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
    mock_mode: bool,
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
        f"> **Data Mode:** `{'mock' if mock_mode else 'live-adzuna'}` | "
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


def brief_node(state: AgentState) -> dict[str, Any]:
    """Synthesize final structured JSON and Markdown Talent Market Brief."""
    parsed = ParsedQuery.model_validate(state.get("parsed_query") or {})
    analytics = MarketAnalytics.model_validate(state.get("analytics") or {})
    fetch_errors = state.get("fetch_errors") or []
    mock_mode = bool(state.get("mock_mode", False))
    retry_count = int(state.get("retry_count") or 0)
    effective_location = state.get("effective_location") or parsed.location or f"{parsed.country.upper()} (Country-wide)"

    brief_source = "deterministic"
    llm = _get_llm(mock_mode=mock_mode)
    has_usable_data = analytics.volume.deduped_count > 0 and not (
        fetch_errors and analytics.volume.deduped_count < 5
    )

    if llm is not None and has_usable_data:
        fallback_llm = _get_fallback_llm(llm, mock_mode=mock_mode)
        system_prompt = (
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

        def _validate_brief(brief: MarketBrief) -> None:
            if not brief.headline.strip() or not brief.executive_summary.strip():
                raise ValueError("MarketBrief headline and executive_summary must be non-empty.")

        try:
            brief_obj, brief_source = _invoke_with_retries_and_fallback(
                primary_llm=llm,
                fallback_llm=fallback_llm,
                build_runnable=lambda candidate: _build_structured_runnable(
                    candidate, MarketBrief, validator=_validate_brief
                ),
                messages=[
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_payload),
                ],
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
        mock_mode=mock_mode,
        fetch_errors=fetch_errors,
        effective_location=effective_location,
    )

    brief_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "mock" if mock_mode else "live",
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