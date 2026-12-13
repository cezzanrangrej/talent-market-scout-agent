"""Shared pytest fixtures isolating environment secrets and stubbing external APIs."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

_ENV_VARS_TO_ISOLATE = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_FALLBACK_MODEL",
    "OPENAI_FALLBACK_API_KEY",
    "OPENAI_FALLBACK_BASE_URL",
    "LLM_MODEL",
    "LLM_FALLBACK_MODEL",
    "ADZUNA_APP_ID",
    "ADZUNA_APP_KEY",
    "ADZUNA_DEFAULT_COUNTRY",
    "SCOUT_MIN_POSTINGS",
    "SCOUT_MAX_RESULTS_PER_QUERY",
)


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading real .env credentials or hitting live APIs unexpectedly."""
    import dotenv

    import app as cli_app
    import src.api as api_mod

    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(cli_app, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(api_mod, "load_dotenv", lambda *args, **kwargs: False)


def build_adzuna_fixture_response(
    url: str,
    params: dict[str, Any],
    timeout: float = 15.0,  # noqa: ARG001
) -> dict[str, Any]:
    """Return a realistic Adzuna API JSON payload for deterministic offline tests."""
    match = re.search(r"/jobs/([a-z]{2})/search/(\d+)$", url)
    country = match.group(1) if match else "us"
    page = int(match.group(2)) if match else 1
    what = str(params.get("what") or "Software Engineer")
    where = params.get("where")
    results_per_page = int(params.get("results_per_page") or 25)

    what_lower = what.lower()
    now = datetime.now(timezone.utc)

    if "staff" in what_lower or "principal" in what_lower:
        base_min, base_max = 185000.0, 245000.0
        role_title = f"Staff {what.title()}" if "staff" not in what_lower else what.title()
    elif "senior" in what_lower or "lead" in what_lower:
        base_min, base_max = 150000.0, 205000.0
        role_title = what.title()
    elif "junior" in what_lower or "entry" in what_lower:
        base_min, base_max = 85000.0, 118000.0
        role_title = what.title()
    else:
        base_min, base_max = 125000.0, 175000.0
        role_title = what.title()

    if country == "gb":
        base_min *= 0.62
        base_max *= 0.62
    elif country == "in":
        base_min *= 0.25
        base_max *= 0.25
    elif country in {"de", "fr", "nl"}:
        base_min *= 0.68
        base_max *= 0.68

    if any(k in what_lower for k in ("data", "ml", "machine learning", "ai")):
        skills_pool = [
            "Python, PyTorch, LangGraph, SQL, Kubernetes, AWS",
            "Python, TensorFlow, RAG, FastAPI, Docker, GCP",
            "Python, Spark, Airflow, dbt, Snowflake, MLOps",
            "PyTorch, Transformers, vLLM, Kubernetes, Ray, CI/CD",
        ]
        category_label = "IT Jobs"
    else:
        skills_pool = [
            "Python, TypeScript, React, PostgreSQL, Docker, AWS",
            "Go, Kubernetes, Terraform, Kafka, Microservices, GCP",
            "Java, Spring Boot, AWS, Redis, CI/CD, SQL",
            "Python, FastAPI, SQL, Docker, Terraform, Linux",
        ]
        category_label = "IT Jobs"

    companies = [
        "Northstar AI Labs",
        "Vanguard Cloud Systems",
        "Meridian Data Corp",
        "Apex FinTech Group",
        "Helios Robotics",
        "Cascadia Health Tech",
        "Pulse Commerce",
        "Strata Infrastructure",
        "Orbital Analytics",
        "Vertex BioCompute",
        "Cobalt Security",
        "Lumina Platforms",
    ]
    default_locs = {
        "us": ["San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Remote, US"],
        "gb": ["London", "Manchester", "Cambridge", "Bristol", "Remote, UK"],
        "ca": ["Toronto, ON", "Vancouver, BC", "Montreal, QC", "Remote, Canada"],
        "de": ["Berlin", "Munich", "Hamburg", "Remote, Germany"],
        "in": ["Bengaluru", "Hyderabad", "Pune", "Gurugram"],
    }
    loc_choices = default_locs.get(country, ["Metro Area", "Capital City", "Remote"])
    if where:
        loc_choices = [where, where, f"{where} (Hybrid)", f"Remote ({where})"]

    total_to_emit = min(results_per_page, 18)
    results: list[dict[str, Any]] = []
    for idx in range(total_to_emit):
        global_idx = (page - 1) * results_per_page + idx
        company = companies[global_idx % len(companies)]
        loc = loc_choices[global_idx % len(loc_choices)]
        days_ago = (global_idx * 2) % 28
        created = (now - timedelta(days=days_ago)).isoformat().replace("+00:00", "Z")
        skills = skills_pool[global_idx % len(skills_pool)]

        if global_idx % 6 == 5:
            s_min, s_max, predicted = None, None, "0"
        else:
            step = ((global_idx % 5) - 2) * 0.08
            s_min = round(base_min * (1.0 + step), -2)
            s_max = round(base_max * (1.0 + step), -2)
            predicted = "1" if global_idx % 4 == 3 else "0"

        is_remote_slot = "Remote" in loc or global_idx % 3 == 0
        title_prefix = "Remote " if is_remote_slot and "Remote" not in role_title else ""
        title_suffix = " (Platform)" if global_idx % 5 == 0 else ""

        if global_idx == 10 and results:
            dup = dict(results[0])
            dup["id"] = f"stub-{country}-{page}-dup"
            results.append(dup)
            continue

        results.append(
            {
                "id": f"stub-{country}-{page}-{global_idx}",
                "title": f"{title_prefix}{role_title}{title_suffix}",
                "company": {"display_name": company},
                "location": {"display_name": loc},
                "salary_min": s_min,
                "salary_max": s_max,
                "salary_is_predicted": predicted,
                "contract_time": "full_time" if global_idx % 7 != 6 else "part_time",
                "contract_type": "permanent" if global_idx % 5 != 4 else "contract",
                "category": {"label": category_label},
                "created": created,
                "description": (
                    f"Seeking a {role_title} at {company}. Core stack: {skills}. "
                    + ("Remote-friendly distributed team. " if is_remote_slot else "Hybrid office collaboration. ")
                    + "Strong ownership, production delivery, and cross-functional impact."
                ),
                "redirect_url": f"https://www.adzuna.com/details/stub-{country}-{page}-{global_idx}",
            }
        )

    return {
        "count": 240 if not where else 84,
        "results": results,
    }


@pytest.fixture
def stub_adzuna_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub Adzuna credentials and HTTP GET calls for offline integration tests."""
    import src.adzuna as adzuna_mod

    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setattr(adzuna_mod, "_http_get_adzuna", build_adzuna_fixture_response)
