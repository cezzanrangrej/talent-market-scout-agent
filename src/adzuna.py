"""Adzuna job search @tool, retry logic, normalization, and deduplication helpers."""

from __future__ import annotations

import re
from typing import Annotated, Any

import requests
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import ADZUNA_BASE_URL, get_adzuna_credentials
from src.state import JobPosting

SUPPORTED_COUNTRIES: set[str] = {
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "gb",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "us",
    "za",
}

COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

COUNTRY_ALIASES: dict[str, str] = {
    "usa": "us",
    "united states": "us",
    "u.s.": "us",
    "uk": "gb",
    "united kingdom": "gb",
    "britain": "gb",
    "england": "gb",
    "canada": "ca",
    "australia": "au",
    "germany": "de",
    "france": "fr",
    "india": "in",
    "singapore": "sg",
    "netherlands": "nl",
    "switzerland": "ch",
    "spain": "es",
    "italy": "it",
    "brazil": "br",
    "mexico": "mx",
    "poland": "pl",
    "new zealand": "nz",
    "austria": "at",
    "belgium": "be",
    "south africa": "za",
}


class AdzunaTransientError(RuntimeError):
    """Retryable Adzuna API error (429, 5xx, timeout, network)."""


class AdzunaConfigError(RuntimeError):
    """Non-retryable Adzuna credential or configuration error."""


class AdzunaRequestError(RuntimeError):
    """Non-retryable 4xx Adzuna request error."""


def normalize_country_code(country: str | None, default: str = "us") -> str:
    """Normalize a country name or ISO code to a supported Adzuna country code."""
    if not country:
        return default
    cleaned = country.strip().lower()
    if cleaned in SUPPORTED_COUNTRIES:
        return cleaned
    if cleaned in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[cleaned]
    return default


def _clean_text(value: Any) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _detect_remote(title: str, location: str, description: str) -> bool:
    haystack = f"{title} {location} {description}".lower()
    patterns = (
        r"\bremote\b",
        r"\bwork from home\b",
        r"\bwfh\b",
        r"\bdistributed team\b",
        r"\bfully remote\b",
    )
    return any(re.search(pattern, haystack) for pattern in patterns)


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def normalize_adzuna_job(
    raw_item: dict[str, Any],
    country: str = "us",
    source_query: str = "",
) -> JobPosting:
    """Normalize a raw Adzuna job JSON object into a JobPosting schema."""
    company_obj = raw_item.get("company") or {}
    company = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    )
    location_obj = raw_item.get("location") or {}
    location = (
        location_obj.get("display_name")
        if isinstance(location_obj, dict)
        else str(location_obj)
    )
    category_obj = raw_item.get("category") or {}
    category = (
        category_obj.get("label")
        if isinstance(category_obj, dict)
        else str(category_obj or "")
    )

    title = _clean_text(raw_item.get("title") or "Untitled Role")
    clean_company = _clean_text(company) or "Unknown"
    clean_location = _clean_text(location) or "Unspecified"
    description = _clean_text(raw_item.get("description") or "")

    salary_min = _to_float_or_none(raw_item.get("salary_min"))
    salary_max = _to_float_or_none(raw_item.get("salary_max"))
    if salary_min and salary_max and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min

    raw_predicted = raw_item.get("salary_is_predicted", False)
    if isinstance(raw_predicted, str):
        salary_is_predicted = raw_predicted.strip().lower() in {"1", "true", "yes"}
    else:
        salary_is_predicted = bool(raw_predicted)

    return JobPosting(
        id=str(raw_item.get("id") or ""),
        title=title,
        company=clean_company,
        location=clean_location,
        country=normalize_country_code(country),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=salary_is_predicted,
        contract_type=raw_item.get("contract_type") or None,
        contract_time=raw_item.get("contract_time") or None,
        category=category or None,
        created=raw_item.get("created") or None,
        description=description,
        redirect_url=raw_item.get("redirect_url") or None,
        is_remote=_detect_remote(title, clean_location, description),
        source_query=source_query,
    )


def _normalize_fingerprint_part(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def build_dedupe_key(job: JobPosting | dict[str, Any]) -> str:
    """Build a deterministic deduplication key for a job posting.

    Prefers normalized (title, company, location) when company is known so
    re-posts across search queries or multiple IDs are collapsed; falls back
    to Adzuna ID when metadata is sparse.
    """
    posting = job if isinstance(job, JobPosting) else JobPosting.model_validate(job)
    title_key = _normalize_fingerprint_part(posting.title)
    company_key = _normalize_fingerprint_part(posting.company)
    location_key = _normalize_fingerprint_part(posting.location)
    if company_key and company_key != "unknown":
        return f"sig::{title_key}|{company_key}|{location_key}"
    if posting.id:
        return f"id::{posting.id}"
    return f"sig::{title_key}|{company_key}|{location_key}"


def _posting_quality_score(job: JobPosting) -> tuple[int, int, int, int]:
    """Rank duplicate postings to retain the most informative record."""
    has_reported_salary = int(
        (job.salary_min is not None or job.salary_max is not None)
        and not job.salary_is_predicted
    )
    has_any_salary = int(job.salary_min is not None or job.salary_max is not None)
    has_contract = int(bool(job.contract_time or job.contract_type))
    desc_len = len(job.description or "")
    return (has_reported_salary, has_any_salary, has_contract, desc_len)


def dedupe_jobs(jobs: list[JobPosting | dict[str, Any]]) -> list[JobPosting]:
    """Deduplicate jobs by Adzuna ID and normalized signature, keeping richest record."""
    seen_ids: dict[str, JobPosting] = {}
    seen_keys: dict[str, JobPosting] = {}

    for raw in jobs:
        posting = raw if isinstance(raw, JobPosting) else JobPosting.model_validate(raw)
        if posting.id and posting.id in seen_ids:
            existing = seen_ids[posting.id]
            if _posting_quality_score(posting) > _posting_quality_score(existing):
                seen_ids[posting.id] = posting
                seen_keys[build_dedupe_key(posting)] = posting
            continue

        key = build_dedupe_key(posting)
        existing_by_key = seen_keys.get(key)
        if existing_by_key is None:
            seen_keys[key] = posting
            if posting.id:
                seen_ids[posting.id] = posting
        elif _posting_quality_score(posting) > _posting_quality_score(existing_by_key):
            seen_keys[key] = posting
            if posting.id:
                seen_ids[posting.id] = posting

    return list(seen_keys.values())


@retry(
    retry=retry_if_exception_type(AdzunaTransientError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.8, min=0.5, max=4.0),
    reraise=True,
)
def _http_get_adzuna(url: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    """Execute an Adzuna HTTP GET request with exponential backoff on transient errors."""
    try:
        resp = requests.get(url, params=params, timeout=timeout)
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise AdzunaTransientError(f"Network error calling Adzuna: {exc}") from exc

    if resp.status_code in {429, 500, 502, 503, 504}:
        raise AdzunaTransientError(
            f"Transient Adzuna HTTP {resp.status_code}: {resp.text[:200]}"
        )
    if resp.status_code in {401, 403}:
        raise AdzunaConfigError(
            f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID and ADZUNA_APP_KEY."
        )
    if resp.status_code >= 400:
        raise AdzunaRequestError(
            f"Adzuna API returned HTTP {resp.status_code}: {resp.text[:200]}"
        )

    try:
        return resp.json()
    except ValueError as exc:
        raise AdzunaTransientError(f"Invalid JSON returned by Adzuna: {exc}") from exc


def fetch_adzuna_jobs(
    what: str,
    where: str | None = None,
    country: str = "us",
    results_per_page: int = 25,
    max_days_old: int = 30,
    page: int = 1,
    full_time: bool | None = None,
    permanent: bool | None = None,
    contract: bool | None = None,
    source_query: str = "",
) -> dict[str, Any]:
    """Query Adzuna Jobs Search API and return normalized jobs + total market count."""
    norm_country = normalize_country_code(country)
    app_id, app_key = get_adzuna_credentials()
    if not app_id or not app_key:
        raise AdzunaConfigError(
            "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment/.env."
        )

    url = f"{ADZUNA_BASE_URL}/{norm_country}/search/{page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "results_per_page": max(1, min(results_per_page, 50)),
        "max_days_old": max(1, min(max_days_old, 90)),
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    if full_time is True:
        params["full_time"] = 1
    if permanent is True:
        params["permanent"] = 1
    if contract is True:
        params["contract"] = 1

    payload = _http_get_adzuna(url, params=params)

    raw_results = payload.get("results") or []
    total_count = int(payload.get("count") or 0)
    normalized = [
        normalize_adzuna_job(item, country=norm_country, source_query=source_query or what)
        for item in raw_results
        if isinstance(item, dict)
    ]
    return {
        "count": total_count,
        "jobs": [job.model_dump() for job in normalized],
    }


class AdzunaSearchInput(BaseModel):
    """Input schema for the Adzuna job search LangChain @tool."""

    what: str = Field(..., description="Job title or skill keywords to search.")
    where: str | None = Field(default=None, description="Optional city, state, or region.")
    country: str = Field(default="us", description="Two-letter Adzuna country code (e.g. us, gb, ca).")
    results_per_page: int = Field(default=50, ge=1, le=50)
    max_days_old: int = Field(default=30, ge=1, le=90)
    page: int = Field(default=1, ge=1, le=10)
    full_time: bool | None = Field(default=None, description="Filter to full-time roles when True.")
    permanent: bool | None = Field(default=None, description="Filter to permanent roles when True.")
    contract: bool | None = Field(default=None, description="Filter to contract roles when True.")
    source_query: Annotated[str, InjectedToolArg] = ""


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    what: str,
    where: str | None = None,
    country: str = "us",
    results_per_page: int = 50,
    max_days_old: int = 30,
    page: int = 1,
    full_time: bool | None = None,
    permanent: bool | None = None,
    contract: bool | None = None,
    source_query: Annotated[str, InjectedToolArg] = "",
) -> dict[str, Any]:
    """Search active job postings on Adzuna and return normalized job records and total market count."""
    return fetch_adzuna_jobs(
        what=what,
        where=where,
        country=country,
        results_per_page=results_per_page,
        max_days_old=max_days_old,
        page=page,
        full_time=full_time,
        permanent=permanent,
        contract=contract,
        source_query=source_query or what,
    )
