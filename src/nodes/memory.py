"""Long-term user preference Store helpers and currency cue parsing."""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from src.analytics import normalize_currency_code
from src.state import UserPreferences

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
