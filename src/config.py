"""Runtime configuration and environment helpers for Talent Market Scout."""

from __future__ import annotations

import os

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_FALLBACK_LLM_MODEL = "gpt-4o"
_DISABLED_FALLBACK_VALUES = {"none", "off", "false", "disabled", "0"}

DEFAULT_MIN_POSTINGS_THRESHOLD = 15
MAX_BROADEN_RETRIES = 2


def is_placeholder(value: str) -> bool:
    """Return True if an env value is blank or still holds a template placeholder."""
    lowered = value.strip().lower()
    return not lowered or lowered.startswith("your_") or "placeholder" in lowered


def is_mock_mode_env() -> bool:
    """Return True if SCOUT_MOCK_MODE is enabled via environment variables."""
    return os.getenv("SCOUT_MOCK_MODE", "").strip().lower() in {"1", "true", "yes"}


def get_default_country() -> str:
    """Return configured raw ADZUNA_DEFAULT_COUNTRY env value or 'us'."""
    return (os.getenv("ADZUNA_DEFAULT_COUNTRY") or "us").strip() or "us"


def get_min_postings_threshold() -> int:
    """Return minimum deduplicated postings before triggering search broadening."""
    raw = (os.getenv("SCOUT_MIN_POSTINGS") or "").strip()
    if not raw:
        return DEFAULT_MIN_POSTINGS_THRESHOLD
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MIN_POSTINGS_THRESHOLD


def get_max_results_per_query() -> int:
    """Return clamped per-query Adzuna results limit (5..50)."""
    raw = (os.getenv("SCOUT_MAX_RESULTS_PER_QUERY") or "").strip()
    if not raw:
        return 50
    try:
        return max(5, min(50, int(raw)))
    except ValueError:
        return 50


def get_adzuna_credentials() -> tuple[str, str]:
    """Return (ADZUNA_APP_ID, ADZUNA_APP_KEY) stripped from environment."""
    return (
        os.getenv("ADZUNA_APP_ID", "").strip(),
        os.getenv("ADZUNA_APP_KEY", "").strip(),
    )


def has_adzuna_credentials() -> bool:
    """Return True when non-placeholder Adzuna credentials are present."""
    app_id, app_key = get_adzuna_credentials()
    return not is_placeholder(app_id) and not is_placeholder(app_key)


def get_openai_api_key() -> str:
    """Return stripped OPENAI_API_KEY from environment."""
    return os.getenv("OPENAI_API_KEY", "").strip()


def get_openai_model() -> str:
    """Return configured primary OpenAI model name."""
    return (
        os.getenv("OPENAI_MODEL")
        or os.getenv("LLM_MODEL")
        or DEFAULT_LLM_MODEL
    ).strip()


def get_openai_fallback_model(primary_model: str) -> str | None:
    """Return distinct fallback model name unless explicitly disabled."""
    raw_fallback = os.getenv("OPENAI_FALLBACK_MODEL") or os.getenv("LLM_FALLBACK_MODEL") or ""
    cleaned = raw_fallback.strip()
    if cleaned.lower() in _DISABLED_FALLBACK_VALUES:
        return None
    if cleaned and not is_placeholder(cleaned):
        candidate = cleaned
    else:
        candidate = (
            DEFAULT_FALLBACK_LLM_MODEL
            if primary_model == DEFAULT_LLM_MODEL
            else DEFAULT_LLM_MODEL
        )
    return None if candidate == primary_model else candidate


def get_openai_fallback_credentials() -> tuple[str, str]:
    """Return optional fallback OpenAI (api_key, base_url)."""
    explicit_key = os.getenv("OPENAI_FALLBACK_API_KEY", "").strip()
    api_key = explicit_key or get_openai_api_key()
    base_url = os.getenv("OPENAI_FALLBACK_BASE_URL", "").strip()
    return (
        "" if is_placeholder(api_key) else api_key,
        "" if is_placeholder(base_url) else base_url,
    )


def get_server_host_port() -> tuple[str, int]:
    """Return (HOST, PORT) for running the FastAPI server."""
    host = (os.getenv("HOST") or "127.0.0.1").strip() or "127.0.0.1"
    raw_port = (os.getenv("PORT") or "8000").strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = 8000
    return host, port
