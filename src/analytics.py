"""Deterministic Python analytics for salary, hiring volume, skills, and confidence."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from src.state import (
    ConfidenceAssessment,
    JobPosting,
    MarketAnalytics,
    NamedCount,
    SalaryStats,
    VolumeMetrics,
)
from src.tools import COUNTRY_CURRENCY, normalize_country_code

# Reject extreme/junk salary ranges (e.g., ₹1L–₹35L => 35x spread) and tiny samples for medians.
MAX_SALARY_SPREAD_RATIO = 3.0
MIN_SALARY_SAMPLE_FOR_MEDIAN = 3

# Generic title words ignored when checking whether a posting matches the requested specialty.
TITLE_GENERIC_TOKENS = {
    "senior",
    "sr",
    "junior",
    "jr",
    "mid",
    "staff",
    "lead",
    "principal",
    "associate",
    "intern",
    "entry",
    "executive",
    "engineer",
    "developer",
    "manager",
    "analyst",
    "specialist",
    "consultant",
    "architect",
    "scientist",
    "designer",
}

ROLE_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ml": ("ml", "machine learning"),
    "machine": ("machine", "ml"),
    "learning": ("learning", "ml"),
    "ai": ("ai", "artificial intelligence", "genai", "llm"),
    "swe": ("swe", "software"),
    "software": ("software", "swe"),
    "pm": ("pm", "product"),
    "product": ("product", "pm"),
    "qa": ("qa", "quality", "test", "sdet"),
    "sre": ("sre", "site reliability", "reliability"),
    "fe": ("fe", "frontend", "front-end"),
    "frontend": ("frontend", "front-end", "fe"),
    "be": ("be", "backend", "back-end"),
    "backend": ("backend", "back-end", "be"),
}

# Curated technical, data, product, and engineering skills for deterministic extraction.
SKILL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Python", r"\bpython\b"),
    ("TypeScript", r"\btypescript\b"),
    ("JavaScript", r"\bjavascript\b"),
    ("Go", r"\bgolang\b|\bgo\s+(?:programming|language|developer|engineer|backend|services?)\b"),
    ("Java", r"\bjava\b"),
    ("C++", r"(?i)(?:^|\s)c\+\+(?:$|\s|,)"),
    ("Rust", r"\brust\b"),
    ("SQL", r"\bsql\b"),
    ("PostgreSQL", r"\bpostgres(?:ql)?\b"),
    ("Snowflake", r"\bsnowflake\b"),
    ("Spark", r"\b(?:apache\s+)?spark\b"),
    ("Airflow", r"\bairflow\b"),
    ("dbt", r"\bdbt\b"),
    ("Kafka", r"\bkafka\b"),
    ("PyTorch", r"\bpytorch\b"),
    ("TensorFlow", r"\btensorflow\b"),
    ("LLM / GenAI", r"\b(?:llms?|large language models?|genai|generative ai)\b"),
    ("RAG", r"\brag\b"),
    ("LangGraph / LangChain", r"\b(?:langgraph|langchain)\b"),
    ("Transformers", r"\btransformers\b"),
    ("MLOps", r"\bmlops\b"),
    ("React", r"\breact(?:\.js)?\b"),
    ("FastAPI", r"\bfastapi\b"),
    ("Docker", r"\bdocker\b"),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("Terraform", r"\bterraform\b"),
    ("AWS", r"\baws\b|\bamazon web services\b"),
    ("GCP", r"\bgcp\b|\bgoogle cloud\b"),
    ("Azure", r"\bazure\b"),
    ("CI/CD", r"\bci/cd\b|\bci-cd\b"),
    ("Product Strategy", r"\bproduct strategy\b"),
    ("A/B Testing", r"\ba/b testing\b|\bexperimentation\b"),
    ("Agile", r"\bagile\b|\bscrum\b"),
    ("Figma", r"\bfigma\b"),
    ("Jira", r"\bjira\b"),
)


def compute_percentile(sorted_values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) from a sorted non-empty list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    pct_clamped = max(0.0, min(100.0, pct))
    rank = (pct_clamped / 100.0) * (len(sorted_values) - 1)
    lower_idx = int(math.floor(rank))
    upper_idx = int(math.ceil(rank))
    if lower_idx == upper_idx:
        return round(sorted_values[lower_idx], 2)
    weight = rank - lower_idx
    val = sorted_values[lower_idx] * (1.0 - weight) + sorted_values[upper_idx] * weight
    return round(val, 2)


def _title_matches_role(job_title: str, target_role: str | None) -> bool:
    """Ensure off-title postings (e.g., Backend Engineer in a Rust search) do not skew salary stats."""
    if not target_role or not job_title:
        return True
    role_tokens = [
        t.lower()
        for t in re.findall(r"[a-zA-Z0-9+#.]+", target_role)
        if len(t) > 1 and t.lower() not in TITLE_GENERIC_TOKENS
    ]
    if not role_tokens:
        return True
    title_lower = job_title.lower()
    for tok in role_tokens:
        candidates = ROLE_TOKEN_SYNONYMS.get(tok, (tok,))
        for cand in candidates:
            if re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", title_lower):
                return True
    return False


def extract_salary_midpoint(job: JobPosting) -> float | None:
    """Return valid positive midpoint (or single bound), rejecting extreme outlier spreads."""
    s_min = job.salary_min if (job.salary_min is not None and job.salary_min > 0) else None
    s_max = job.salary_max if (job.salary_max is not None and job.salary_max > 0) else None
    if s_min is not None and s_max is not None:
        if s_min > s_max:
            s_min, s_max = s_max, s_min
        if (s_max / s_min) > MAX_SALARY_SPREAD_RATIO:
            return None
        return (s_min + s_max) / 2.0
    if s_min is not None:
        return s_min
    if s_max is not None:
        return s_max
    return None


def compute_salary_stats(
    jobs: list[JobPosting],
    currency: str = "USD",
    target_role: str | None = None,
) -> SalaryStats:
    """Compute deterministic compensation statistics across title-relevant job postings."""
    midpoints: list[float] = []
    reported_midpoints: list[float] = []
    predicted_count = 0
    reported_count = 0
    missing_count = 0

    for job in jobs:
        if not _title_matches_role(job.title, target_role):
            missing_count += 1
            continue
        midpoint = extract_salary_midpoint(job)
        if midpoint is None:
            missing_count += 1
            continue
        midpoints.append(midpoint)
        if job.salary_is_predicted:
            predicted_count += 1
        else:
            reported_count += 1
            reported_midpoints.append(midpoint)

    total_jobs = len(jobs)
    total_with_salary = len(midpoints)
    coverage_ratio = round(total_with_salary / total_jobs, 4) if total_jobs > 0 else 0.0

    if not midpoints:
        return SalaryStats(
            currency=currency,
            reported_count=0,
            predicted_count=0,
            total_with_salary=0,
            missing_count=missing_count,
            coverage_ratio=0.0,
        )

    midpoints.sort()
    reported_midpoints.sort()

    has_enough_for_median = len(midpoints) >= MIN_SALARY_SAMPLE_FOR_MEDIAN
    p25 = compute_percentile(midpoints, 25) if has_enough_for_median else None
    p75 = compute_percentile(midpoints, 75) if has_enough_for_median else None
    iqr = round(p75 - p25, 2) if (p25 is not None and p75 is not None) else None

    return SalaryStats(
        currency=currency,
        reported_count=reported_count,
        predicted_count=predicted_count,
        total_with_salary=total_with_salary,
        missing_count=missing_count,
        coverage_ratio=coverage_ratio,
        min=round(midpoints[0], 2),
        p10=compute_percentile(midpoints, 10) if has_enough_for_median else None,
        p25=p25,
        median=compute_percentile(midpoints, 50) if has_enough_for_median else None,
        mean=round(sum(midpoints) / len(midpoints), 2) if has_enough_for_median else None,
        p75=p75,
        p90=compute_percentile(midpoints, 90) if has_enough_for_median else None,
        max=round(midpoints[-1], 2),
        iqr=iqr,
        reported_median=(
            compute_percentile(reported_midpoints, 50)
            if len(reported_midpoints) >= MIN_SALARY_SAMPLE_FOR_MEDIAN
            else None
        ),
    )


def _to_named_counts(counter: Counter[str], total: int, limit: int = 8) -> list[NamedCount]:
    if total <= 0:
        return []
    return [
        NamedCount(name=name, count=count, share=round(count / total, 4))
        for name, count in counter.most_common(limit)
    ]


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        normalized = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def extract_skills_from_text(text: str) -> list[str]:
    """Return unique skill names matched deterministically in text."""
    if not text:
        return []
    found: list[str] = []
    for label, pattern in SKILL_PATTERNS:
        flags = 0 if pattern.startswith("(?i)") else re.IGNORECASE
        if re.search(pattern, text, flags):
            found.append(label)
    return found


def compute_volume_metrics(
    jobs: list[JobPosting],
    total_api_count: int,
    fetched_count: int,
    reference_time: datetime | None = None,
) -> VolumeMetrics:
    """Compute deterministic demand volume, composition, recency, and skill frequencies."""
    deduped_count = len(jobs)
    duplicate_count = max(0, fetched_count - deduped_count)
    duplicate_rate = round(duplicate_count / fetched_count, 4) if fetched_count > 0 else 0.0

    ref_now = reference_time or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    remote_count = 0
    recency_7d = 0
    recency_14d = 0
    recency_30d_plus = 0

    contract_time_counter: Counter[str] = Counter()
    contract_type_counter: Counter[str] = Counter()
    company_counter: Counter[str] = Counter()
    location_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()

    for job in jobs:
        if job.is_remote:
            remote_count += 1

        ct_time = (job.contract_time or "unspecified").strip().lower()
        contract_time_counter[ct_time] += 1

        ct_type = (job.contract_type or "unspecified").strip().lower()
        contract_type_counter[ct_type] += 1

        if job.company and job.company.lower() != "unknown":
            company_counter[job.company] += 1
        if job.location and job.location.lower() != "unspecified":
            location_counter[job.location] += 1
        if job.category:
            category_counter[job.category] += 1

        created_dt = _parse_iso_datetime(job.created)
        if created_dt is not None:
            age_days = max(0.0, (ref_now - created_dt).total_seconds() / 86400.0)
            if age_days <= 7.0:
                recency_7d += 1
            elif age_days <= 14.0:
                recency_14d += 1
            elif age_days > 30.0:
                recency_30d_plus += 1

        combined_text = f"{job.title} {job.description}"
        for skill in extract_skills_from_text(combined_text):
            skill_counter[skill] += 1

    remote_share = round(remote_count / deduped_count, 4) if deduped_count > 0 else 0.0

    return VolumeMetrics(
        total_api_count=max(total_api_count, deduped_count),
        fetched_count=fetched_count,
        deduped_count=deduped_count,
        duplicate_count=duplicate_count,
        duplicate_rate=duplicate_rate,
        remote_count=remote_count,
        remote_share=remote_share,
        recency_7d=recency_7d,
        recency_14d=recency_14d,
        recency_30d_plus=recency_30d_plus,
        contract_time_breakdown=dict(contract_time_counter),
        contract_type_breakdown=dict(contract_type_counter),
        top_companies=_to_named_counts(company_counter, deduped_count, limit=8),
        top_locations=_to_named_counts(location_counter, deduped_count, limit=8),
        top_categories=_to_named_counts(category_counter, deduped_count, limit=5),
        top_skills=_to_named_counts(skill_counter, deduped_count, limit=12),
    )


def compute_confidence(
    salary: SalaryStats,
    volume: VolumeMetrics,
    fetch_errors: list[str] | None = None,
) -> ConfidenceAssessment:
    """Compute a transparent 0.0-1.0 confidence score and quality warnings."""
    warnings: list[str] = []
    errors = fetch_errors or []

    # 1. Sample size factor (saturates at 50 unique postings)
    sample_factor = min(1.0, volume.deduped_count / 50.0)
    if volume.deduped_count == 0:
        warnings.append("Zero matching postings found; check role keywords or widen location.")
    elif volume.deduped_count < 15:
        warnings.append(
            f"Small sample size ({volume.deduped_count} unique postings); percentiles may be volatile."
        )

    # 2. Total salary coverage (role-matched, outlier-filtered)
    coverage_factor = min(1.0, salary.coverage_ratio / 0.7) if salary.coverage_ratio > 0 else 0.0
    if volume.deduped_count > 0 and salary.total_with_salary < MIN_SALARY_SAMPLE_FOR_MEDIAN:
        warnings.append(
            f"Only {salary.total_with_salary} valid role-matched salary sample(s) after filtering "
            f"off-title postings and extreme ranges (minimum {MIN_SALARY_SAMPLE_FOR_MEDIAN} required); "
            "median and percentiles withheld."
        )
    elif volume.deduped_count > 0 and salary.coverage_ratio < 0.4:
        warnings.append(
            f"Low total salary coverage ({salary.coverage_ratio:.0%}); compensation bands may skew."
        )

    # 3. Employer-reported (non-predicted) salary quality factor
    employer_disclosure_rate = (
        salary.reported_count / volume.deduped_count if volume.deduped_count > 0 else 0.0
    )
    if salary.total_with_salary > 0:
        reported_ratio = salary.reported_count / salary.total_with_salary
        if reported_ratio < 0.5:
            warnings.append(
                f"{salary.predicted_count}/{salary.total_with_salary} salary figures are Adzuna-predicted "
                f"estimates (employer pay disclosure: {employer_disclosure_rate:.1%})."
            )
    else:
        reported_ratio = 0.0

    # Flag material divergence between employer-reported and predicted-inclusive medians
    if (
        salary.reported_median is not None
        and salary.median is not None
        and salary.median > 0
        and salary.reported_count >= MIN_SALARY_SAMPLE_FOR_MEDIAN
    ):
        pct_gap = abs(salary.reported_median - salary.median) / salary.median
        if pct_gap >= 0.15:
            warnings.append(
                f"Reported-only median ({salary.currency} {salary.reported_median:,.0f}) diverges "
                f"{pct_gap:.0%} from overall median ({salary.currency} {salary.median:,.0f}); "
                "Adzuna estimates may skew true employer bands."
            )

    # 4. Fetch reliability factor
    fetch_health = max(0.0, 1.0 - 0.25 * len(errors))
    if errors:
        warnings.append(f"{len(errors)} query error(s) occurred during data collection.")

    if volume.deduped_count == 0:
        score = 0.0
    else:
        raw_score = (
            0.45 * sample_factor
            + 0.15 * coverage_factor
            + 0.30 * employer_disclosure_rate
            + 0.10 * fetch_health
        )
        # Guardrail: never report HIGH when employer-reported pay is sparse, sample is small, or median is withheld
        if employer_disclosure_rate < 0.30 or volume.deduped_count < 20 or salary.median is None:
            raw_score = min(raw_score, 0.69)
        score = round(max(0.0, min(1.0, raw_score)), 3)

    if score >= 0.72:
        level = "high"
    elif score >= 0.45:
        level = "medium"
    else:
        level = "low"

    return ConfidenceAssessment(
        score=score,
        level=level,
        factors={
            "sample_size": round(sample_factor, 3),
            "salary_coverage": round(coverage_factor, 3),
            "reported_salary_ratio": round(reported_ratio, 3),
            "employer_disclosure_rate": round(employer_disclosure_rate, 3),
            "fetch_health": round(fetch_health, 3),
        },
        warnings=warnings,
    )


def _select_sample_postings(
    jobs: list[JobPosting],
    limit: int = 5,
    target_role: str | None = None,
) -> list[dict[str, Any]]:
    """Select representative postings (preferring role-matched listings with valid reported salaries)."""
    ranked = sorted(
        jobs,
        key=lambda j: (
            int(_title_matches_role(j.title, target_role)),
            int(extract_salary_midpoint(j) is not None and not j.salary_is_predicted),
            int(extract_salary_midpoint(j) is not None),
            j.created or "",
        ),
        reverse=True,
    )
    samples: list[dict[str, Any]] = []
    for job in ranked[:limit]:
        samples.append(
            {
                "id": job.id,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "salary_min": job.salary_min,
                "salary_max": job.salary_max,
                "salary_is_predicted": job.salary_is_predicted,
                "is_remote": job.is_remote,
                "created": job.created,
                "redirect_url": job.redirect_url,
            }
        )
    return samples


def run_market_analytics(
    jobs: list[JobPosting | dict[str, Any]],
    total_api_count: int = 0,
    fetched_count: int | None = None,
    country: str = "us",
    fetch_errors: list[str] | None = None,
    reference_time: datetime | None = None,
    target_role: str | None = None,
) -> MarketAnalytics:
    """Run the complete deterministic analytics pipeline over deduped job postings."""
    parsed_jobs = [
        j if isinstance(j, JobPosting) else JobPosting.model_validate(j) for j in jobs
    ]
    norm_country = normalize_country_code(country)
    currency = COUNTRY_CURRENCY.get(norm_country, "USD")

    salary = compute_salary_stats(parsed_jobs, currency=currency, target_role=target_role)
    volume = compute_volume_metrics(
        parsed_jobs,
        total_api_count=total_api_count,
        fetched_count=fetched_count if fetched_count is not None else len(parsed_jobs),
        reference_time=reference_time,
    )
    confidence = compute_confidence(salary, volume, fetch_errors=fetch_errors)
    sample_postings = _select_sample_postings(parsed_jobs, limit=5, target_role=target_role)

    return MarketAnalytics(
        salary=salary,
        volume=volume,
        confidence=confidence,
        sample_postings=sample_postings,
    )