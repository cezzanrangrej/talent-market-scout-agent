"""Unit tests for deterministic Python analytics and edge cases."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.analytics import (
    compute_confidence,
    compute_percentile,
    compute_salary_stats,
    compute_volume_metrics,
    extract_salary_midpoint,
    extract_skills_from_text,
    run_market_analytics,
)
from src.state import JobPosting


def test_compute_percentile_edge_cases() -> None:
    assert compute_percentile([], 50) is None
    assert compute_percentile([120000.0], 25) == 120000.0
    assert compute_percentile([120000.0], 90) == 120000.0

    vals = [100000.0, 120000.0, 140000.0, 160000.0]
    assert compute_percentile(vals, 0) == 100000.0
    assert compute_percentile(vals, 50) == 130000.0
    assert compute_percentile(vals, 25) == 115000.0
    assert compute_percentile(vals, 75) == 145000.0
    assert compute_percentile(vals, 100) == 160000.0


def test_extract_salary_midpoint_handles_bounds_and_invalid_values() -> None:
    both = JobPosting(id="1", title="Eng", salary_min=100000, salary_max=140000)
    assert extract_salary_midpoint(both) == 120000.0

    swapped = JobPosting(id="2", title="Eng", salary_min=150000, salary_max=110000)
    assert extract_salary_midpoint(swapped) == 130000.0

    only_min = JobPosting(id="3", title="Eng", salary_min=95000, salary_max=None)
    assert extract_salary_midpoint(only_min) == 95000.0

    zero_neg = JobPosting(id="4", title="Eng", salary_min=0, salary_max=-500)
    assert extract_salary_midpoint(zero_neg) is None


def test_compute_salary_stats_empty_and_mixed_predicted() -> None:
    empty_stats = compute_salary_stats([], currency="USD")
    assert empty_stats.total_with_salary == 0
    assert empty_stats.median is None
    assert empty_stats.coverage_ratio == 0.0

    jobs = [
        JobPosting(id="1", title="A", salary_min=100000, salary_max=120000, salary_is_predicted=False),
        JobPosting(id="2", title="B", salary_min=140000, salary_max=160000, salary_is_predicted=False),
        JobPosting(id="3", title="C", salary_min=180000, salary_max=200000, salary_is_predicted=True),
        JobPosting(id="4", title="D", salary_min=None, salary_max=None, salary_is_predicted=False),
    ]
    stats = compute_salary_stats(jobs, currency="USD")
    assert stats.currency == "USD"
    assert stats.reported_count == 2
    assert stats.predicted_count == 1
    assert stats.total_with_salary == 3
    assert stats.missing_count == 1
    assert stats.coverage_ratio == 0.75
    assert stats.min == 110000.0
    assert stats.median == 150000.0
    assert stats.max == 190000.0
    assert stats.reported_median is None
    assert stats.iqr == pytest.approx(40000.0)


def test_volume_metrics_recency_skills_and_dedupe_rate() -> None:
    ref = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    jobs = [
        JobPosting(
            id="1",
            title="Remote Senior Python ML Engineer",
            company="Acme AI",
            location="Remote, US",
            is_remote=True,
            contract_time="full_time",
            contract_type="permanent",
            created=(ref - timedelta(days=2)).isoformat(),
            description="Requires Python, PyTorch, LangGraph, and Kubernetes.",
        ),
        JobPosting(
            id="2",
            title="ML Platform Engineer",
            company="Beta Corp",
            location="Austin, TX",
            is_remote=False,
            contract_time="full_time",
            contract_type="contract",
            created=(ref - timedelta(days=10)).isoformat(),
            description="Build pipelines with Python, SQL, AWS, and Docker.",
        ),
        JobPosting(
            id="3",
            title="Staff AI Engineer",
            company="Acme AI",
            location="Austin, TX",
            is_remote=False,
            created=(ref - timedelta(days=35)).isoformat(),
            description="Work with PyTorch and AWS.",
        ),
    ]
    vol = compute_volume_metrics(
        jobs,
        total_api_count=50,
        fetched_count=5,
        reference_time=ref,
    )
    assert vol.total_api_count == 50
    assert vol.fetched_count == 5
    assert vol.deduped_count == 3
    assert vol.duplicate_count == 2
    assert vol.duplicate_rate == pytest.approx(0.4)
    assert vol.remote_count == 1
    assert vol.remote_share == pytest.approx(0.3333, rel=1e-3)
    assert vol.recency_7d == 1
    assert vol.recency_14d == 1
    assert vol.recency_15_30d == 0
    assert vol.recency_30d_plus == 1
    assert vol.top_companies[0].name == "Acme AI"
    assert vol.top_companies[0].count == 2

    skill_names = {s.name: s.count for s in vol.top_skills}
    assert skill_names["Python"] == 2
    assert skill_names["PyTorch"] == 2
    assert skill_names["AWS"] == 2
    assert skill_names["LangGraph / LangChain"] == 1


def test_confidence_scoring_zero_small_and_high_samples() -> None:
    # Zero postings -> 0.0 low confidence
    zero = run_market_analytics([], total_api_count=0, fetched_count=0, country="us")
    assert zero.confidence.score == 0.0
    assert zero.confidence.level == "low"
    assert any("Zero matching postings" in w for w in zero.confidence.warnings)

    # Small sample with predicted salaries and fetch error -> low/medium with warnings
    small_jobs = [
        JobPosting(
            id=str(i),
            title="Engineer",
            salary_min=100000,
            salary_max=120000,
            salary_is_predicted=True,
        )
        for i in range(4)
    ]
    small = run_market_analytics(
        small_jobs,
        total_api_count=4,
        fetched_count=4,
        country="gb",
        fetch_errors=["[secondary] timeout"],
    )
    assert small.salary.currency == "GBP"
    assert small.confidence.level == "low"
    assert len(small.confidence.warnings) >= 3

    # Large sample with reported salaries and no errors -> high confidence
    large_jobs = [
        JobPosting(
            id=str(i),
            title="Senior Data Engineer",
            company=f"Co {i}",
            location="Austin, TX",
            salary_min=140000 + i * 500,
            salary_max=170000 + i * 500,
            salary_is_predicted=False,
        )
        for i in range(50)
    ]
    high = run_market_analytics(large_jobs, total_api_count=120, fetched_count=50, country="us")
    assert high.confidence.level == "high"
    assert high.confidence.score >= 0.9
    assert high.confidence.warnings == []


def test_extract_skills_from_text_matches_cleanly() -> None:
    skills = extract_skills_from_text("Looking for Python, C++, K8s, GenAI, and PostgreSQL.")
    assert "Python" in skills
    assert "C++" in skills
    assert "Kubernetes" in skills
    assert "LLM / GenAI" in skills
    assert "PostgreSQL" in skills

def test_confidence_capped_when_predicted_salaries_dominate() -> None:
    predicted_heavy_jobs = [
        JobPosting(
            id=str(i),
            title="ML Engineer",
            company=f"Co {i}",
            location="Austin, TX",
            salary_min=120000,
            salary_max=140000,
            salary_is_predicted=(i != 0),
        )
        for i in range(30)
    ]
    result = run_market_analytics(predicted_heavy_jobs, total_api_count=200, fetched_count=30, country="us")
    assert result.confidence.level == "medium"
    assert result.confidence.score <= 0.69
    assert any("Adzuna-predicted" in w for w in result.confidence.warnings)


def test_go_skill_does_not_match_plain_english_go() -> None:
    from src.analytics import extract_skills_from_text

    skills = extract_skills_from_text("Own go-to-market product strategy and Agile roadmap.")
    assert "Product Strategy" in skills
    assert "Go" not in skills
    assert "Go" in extract_skills_from_text("Build backend services using Go programming and Kubernetes.")


def test_salary_guardrails_outlier_off_title_and_min_sample() -> None:
    outlier = JobPosting(
        id="outlier",
        title="Rust Engineer",
        salary_min=100000.0,
        salary_max=3500000.0,
        salary_is_predicted=False,
    )
    assert extract_salary_midpoint(outlier) is None

    jobs = [
        outlier,
        JobPosting(
            id="off-title",
            title="Senior Backend Engineer",
            salary_min=150000.0,
            salary_max=200000.0,
            salary_is_predicted=False,
        ),
        JobPosting(
            id="rust-1",
            title="Senior Rust Engineer",
            salary_min=140000.0,
            salary_max=180000.0,
            salary_is_predicted=False,
        ),
        JobPosting(
            id="rust-2",
            title="Rust Systems Engineer",
            salary_min=160000.0,
            salary_max=210000.0,
            salary_is_predicted=False,
        ),
    ]
    stats = compute_salary_stats(jobs, currency="INR", target_role="Rust Engineer")
    assert stats.total_with_salary == 2
    assert stats.missing_count == 2
    assert stats.median is None
    assert stats.p10 is None
    assert stats.p25 is None
    assert stats.p75 is None
    assert stats.p90 is None
    assert stats.mean is None
    assert stats.iqr is None
    assert stats.reported_median is None
    assert stats.min == 160000.0
    assert stats.max == 185000.0


def test_volume_recency_15_to_30_days_not_in_30d_plus() -> None:
    ref = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    jobs = [
        JobPosting(
            id="1",
            title="Backend Engineer",
            created=(ref - timedelta(days=20)).isoformat(),
        ),
        JobPosting(
            id="2",
            title="Backend Engineer",
            created=(ref - timedelta(days=30)).isoformat(),
        ),
        JobPosting(
            id="3",
            title="Backend Engineer",
            created=(ref - timedelta(days=35)).isoformat(),
        ),
    ]
    vol = compute_volume_metrics(jobs, total_api_count=3, fetched_count=3, reference_time=ref)
    assert vol.recency_7d == 0
    assert vol.recency_14d == 0
    assert vol.recency_15_30d == 2
    assert vol.recency_30d_plus == 1


def test_title_matching_excludes_off_discipline_and_missing_specialty() -> None:
    from src.analytics import _title_matches_role

    # Off-discipline: "AI Data Science" must not match "Senior Data Engineer"
    assert _title_matches_role("AI Data Science", "Senior Data Engineer") is False
    assert _title_matches_role("Data Analyst", "Senior Data Engineer") is False
    assert _title_matches_role("Senior Data Engineer", "Senior Data Engineer") is True
    assert _title_matches_role("Senior Data Quality Engineer", "Senior Data Engineer") is True

    # Partial generic/specialty token: "Systems Engineer" without "Rust" must not match "Rust Systems Engineer"
    assert _title_matches_role("Systems Engineer", "Rust Systems Engineer") is False
    assert _title_matches_role("Senior Rust Systems Engineer", "Rust Systems Engineer") is True

    # Longer (>3 non-generic tokens) role requires core specialty token ("rust")
    long_target = "Senior Staff Rust Distributed Systems Platform Engineer"
    assert _title_matches_role("Senior Distributed Systems Platform Engineer", long_target) is False
    assert _title_matches_role("Senior Rust Distributed Systems Engineer", long_target) is True


def test_low_salary_unit_mismatch_and_senior_warning() -> None:
    # Obvious unit mismatches (< $15k USD or < ₹100k INR) are rejected into missing_count
    usd_monthly = JobPosting(id="u1", title="Backend Engineer", salary_min=6000.0, salary_max=8000.0)
    assert extract_salary_midpoint(usd_monthly, currency="USD") is None

    inr_monthly = JobPosting(id="i1", title="Backend Engineer", salary_min=60000.0, salary_max=80000.0)
    assert extract_salary_midpoint(inr_monthly, currency="INR") is None

    # Senior/Lead INR postings like ₹151.2k–₹184.8k and ₹350k are flagged in suspicious_low_count & warnings
    jobs = [
        JobPosting(
            id="s1",
            title="Senior Business Intelligence Data Engineer",
            salary_min=151200.0,
            salary_max=184800.0,
            salary_is_predicted=False,
        ),
        JobPosting(
            id="s2",
            title="Senior Data Engineer",
            salary_min=1600000.0,
            salary_max=2000000.0,
            salary_is_predicted=False,
        ),
        JobPosting(
            id="s3",
            title="Senior Data Engineer",
            salary_min=1800000.0,
            salary_max=2200000.0,
            salary_is_predicted=False,
        ),
    ]
    res = run_market_analytics(
        jobs, total_api_count=3, fetched_count=3, country="in", target_role="Senior Data Engineer"
    )
    assert res.salary.suspicious_low_count == 1
    assert any("suspiciously low" in w for w in res.confidence.warnings)


def test_confidence_capped_low_when_zero_valid_salaries() -> None:
    jobs = [
        JobPosting(
            id=str(i),
            title="Engineer",
            company=f"Co {i}",
            location="Bengaluru",
            salary_min=None,
            salary_max=None,
        )
        for i in range(50)
    ]
    res = run_market_analytics(jobs, total_api_count=500, fetched_count=50, country="in")
    assert res.salary.total_with_salary == 0
    assert res.confidence.score <= 0.40
    assert res.confidence.level == "low"


def test_convert_salary_currency_and_run_market_analytics_with_preference() -> None:
    jobs = [
        JobPosting(
            id=str(i),
            title="Backend Engineer",
            company=f"Co {i}",
            location="Bengaluru",
            salary_min=1_680_000.0,
            salary_max=2_520_000.0,
            salary_is_predicted=False,
        )
        for i in range(4)
    ]

    native_res = run_market_analytics(jobs, total_api_count=4, fetched_count=4, country="in")
    assert native_res.salary.currency == "INR"
    assert native_res.salary.native_currency is None
    assert native_res.salary.median == 2_100_000.0

    usd_res = run_market_analytics(
        jobs,
        total_api_count=4,
        fetched_count=4,
        country="in",
        preferred_currency="USD",
    )
    assert usd_res.salary.currency == "USD"
    assert usd_res.salary.native_currency == "INR"
    assert usd_res.salary.fx_rate_applied is not None
    assert usd_res.salary.median == 25_000.0
    assert usd_res.salary.reported_median == 25_000.0
    assert any("converted from native INR to preferred USD" in w for w in usd_res.confidence.warnings)
