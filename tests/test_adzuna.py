"""Unit tests for Adzuna client, retry logic, normalization, and deduplication."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.adzuna import (
    AdzunaConfigError,
    AdzunaRequestError,
    AdzunaTransientError,
    _http_get_adzuna,
    dedupe_jobs,
    fetch_adzuna_jobs,
    normalize_adzuna_job,
    normalize_country_code,
    search_adzuna_jobs,
)


def test_normalize_country_code() -> None:
    assert normalize_country_code("USA") == "us"
    assert normalize_country_code("United Kingdom") == "gb"
    assert normalize_country_code("uk") == "gb"
    assert normalize_country_code("India") == "in"
    assert normalize_country_code("unknown-country", default="ca") == "ca"
    assert normalize_country_code(None, default="us") == "us"


def test_normalize_adzuna_job_handles_edge_cases() -> None:
    raw = {
        "id": 99123,
        "title": "  Remote   Staff   Engineer  ",
        "company": {"display_name": "Acme Labs"},
        "location": {"display_name": "Austin, TX"},
        "salary_min": 210000,
        "salary_max": 180000,  # inverted intentionally
        "salary_is_predicted": "1",
        "contract_time": "full_time",
        "contract_type": "permanent",
        "category": {"label": "IT Jobs"},
        "created": "2026-12-10T10:00:00Z",
        "description": "Work from home building Python services.",
        "redirect_url": "https://example.com/job/99123",
    }
    job = normalize_adzuna_job(raw, country="us", source_query="primary")
    assert job.id == "99123"
    assert job.title == "Remote Staff Engineer"
    assert job.salary_min == 180000.0
    assert job.salary_max == 210000.0
    assert job.salary_is_predicted is True
    assert job.is_remote is True
    assert job.source_query == "primary"


def test_dedupe_jobs_prefers_reported_salary_and_collapses_fingerprints() -> None:
    jobs = [
        normalize_adzuna_job(
            {
                "id": "101",
                "title": "Senior Python Developer",
                "company": {"display_name": "Orbital AI"},
                "location": {"display_name": "New York, NY"},
                "salary_min": None,
                "salary_max": None,
                "description": "Short desc",
            },
            source_query="q1",
        ),
        normalize_adzuna_job(
            {
                "id": "202",  # Different Adzuna ID, same normalized title/company/location
                "title": "Senior Python Developer!",
                "company": {"display_name": "Orbital AI"},
                "location": {"display_name": "New York, NY"},
                "salary_min": 160000,
                "salary_max": 190000,
                "salary_is_predicted": "0",
                "description": "Much richer description with Python and FastAPI.",
            },
            source_query="q2",
        ),
        normalize_adzuna_job(
            {
                "id": "101",  # Exact ID duplicate
                "title": "Senior Python Developer",
                "company": {"display_name": "Orbital AI"},
                "location": {"display_name": "New York, NY"},
                "salary_min": None,
                "salary_max": None,
            },
            source_query="q3",
        ),
    ]
    deduped = dedupe_jobs(jobs)
    assert len(deduped) == 1
    assert deduped[0].id == "202"
    assert deduped[0].salary_min == 160000.0


def test_http_get_adzuna_retries_transient_then_succeeds() -> None:
    resp_429 = MagicMock(status_code=429, text="rate limited")
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {"count": 5, "results": []}

    with patch("src.adzuna.requests.get", side_effect=[resp_429, resp_ok]) as mock_get:
        data = _http_get_adzuna("https://api.adzuna.com/test", params={"what": "ml"})
        assert data == {"count": 5, "results": []}
        assert mock_get.call_count == 2


def test_http_get_adzuna_fails_fast_on_auth_and_bad_request() -> None:
    resp_401 = MagicMock(status_code=401, text="Unauthorized")
    with patch("src.adzuna.requests.get", return_value=resp_401) as mock_get:
        with pytest.raises(AdzunaConfigError):
            _http_get_adzuna("https://api.adzuna.com/test", params={})
        assert mock_get.call_count == 1

    resp_400 = MagicMock(status_code=400, text="Bad query")
    with patch("src.adzuna.requests.get", return_value=resp_400) as mock_get:
        with pytest.raises(AdzunaRequestError):
            _http_get_adzuna("https://api.adzuna.com/test", params={})
        assert mock_get.call_count == 1


def test_http_get_adzuna_retries_timeout_and_exhausts() -> None:
    with patch("src.adzuna.requests.get", side_effect=requests.Timeout("timed out")) as mock_get:
        with pytest.raises(AdzunaTransientError):
            _http_get_adzuna("https://api.adzuna.com/test", params={})
        assert mock_get.call_count == 3


def test_fetch_adzuna_jobs_requires_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    with pytest.raises(AdzunaConfigError):
        fetch_adzuna_jobs(what="Data Engineer")


def test_langchain_tool_executes_and_normalizes_adzuna_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "count": 12,
        "results": [
            {
                "id": "adz-1",
                "title": "Machine Learning Engineer",
                "company": {"display_name": "Northstar AI"},
                "location": {"display_name": "Austin, TX"},
                "salary_min": 140000,
                "salary_max": 180000,
                "salary_is_predicted": "0",
                "description": "Python and PyTorch in production.",
            }
        ],
    }
    with patch("src.adzuna.requests.get", return_value=resp_ok) as mock_get:
        result = search_adzuna_jobs.invoke({"what": "Machine Learning Engineer", "country": "us"})
    assert mock_get.call_count == 1
    assert result["count"] == 12
    assert len(result["jobs"]) == 1
    assert result["jobs"][0]["title"] == "Machine Learning Engineer"
