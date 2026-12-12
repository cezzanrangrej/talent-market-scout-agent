"""ChatOpenAI client setup, structured coercion, retries, and fallback model wiring."""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar

from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from openai import (
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
)
from pydantic import BaseModel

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
