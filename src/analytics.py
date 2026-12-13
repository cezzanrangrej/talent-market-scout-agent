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
from src.adzuna import COUNTRY_CURRENCY, normalize_country_code

# Reject extreme/junk salary ranges (e.g., ₹1L–₹35L => 35x spread) and tiny samples for medians.
MAX_SALARY_SPREAD_RATIO = 3.0
MIN_SALARY_SAMPLE_FOR_MEDIAN = 3

# Reject clear unit mismatches (e.g. monthly/hourly amounts entered into annual salary fields).
MIN_ANNUAL_SALARY_BY_CURRENCY: dict[str, float] = {
    "INR": 100_000.0,
    "USD": 15_000.0,
    "GBP": 15_000.0,
    "EUR": 15_000.0,
    "CAD": 15_000.0,
    "AUD": 15_000.0,
    "CHF": 15_000.0,
    "SGD": 15_000.0,
    "NZD": 15_000.0,
}

# Flag suspiciously low midpoints when job/target role is senior, lead, staff, or executive.
SENIOR_LOW_SALARY_THRESHOLD: dict[str, float] = {
    "INR": 500_000.0,
    "USD": 45_000.0,
    "GBP": 40_000.0,
    "EUR": 40_000.0,
    "CAD": 45_000.0,
    "AUD": 45_000.0,
    "CHF": 50_000.0,
    "SGD": 45_000.0,
    "NZD": 45_000.0,
}

SENIOR_LEVEL_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|staff|lead|principal|architect|director|vp|head|executive)\b",
    re.IGNORECASE,
)

# Indicative units per 1 USD for cross-currency user preference conversion.
FX_RATES_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "CAD": 1.39,
    "AUD": 1.53,
    "SGD": 1.34,
    "CHF": 0.88,
    "NZD": 1.68,
    "BRL": 5.80,
    "MXN": 20.0,
    "PLN": 4.05,
    "ZAR": 18.10,
}

CURRENCY_ALIASES: dict[str, str] = {
    "usd": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "sterling": "GBP",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "cad": "CAD",
    "aud": "AUD",
    "sgd": "SGD",
    "chf": "CHF",
    "nzd": "NZD",
    "brl": "BRL",
    "mxn": "MXN",
    "pln": "PLN",
    "zar": "ZAR",
}

# Role-function families so e.g. "AI Data Science" does not match "Senior Data Engineer".
TITLE_FUNCTION_GROUPS: dict[str, set[str]] = {
    "engineering": {
        "engineer",
        "engineering",
        "developer",
        "programmer",
        "architect",
        "sre",
        "devops",
        "swe",
        "sdet",
    },
    "science": {"scientist", "science", "researcher"},
    "analytics": {"analyst", "analytics"},
    "management": {"manager", "director", "head", "vp", "pm"},
    "design": {"designer", "ux", "ui"},
}

CORE_SPECIALTY_TOKENS = {
    "rust",
    "python",
    "java",
    "golang",
    "go",
    "c++",
    "typescript",
    "javascript",
    "ml",
    "ai",
    "data",
    "backend",
    "frontend",
    "fullstack",
    "full-stack",
    "cloud",
    "devops",
    "sre",
    "security",
    "ios",
    "android",
    "embedded",
    "react",
    "kubernetes",
    "aws",
    "gcp",
    "azure",
    "product",
    "qa",
}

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


def _token_matches_title(tok: str, title_lower: str) -> bool:
    candidates = ROLE_TOKEN_SYNONYMS.get(tok, (tok,))
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", title_lower)
        for cand in candidates
    )


def _title_matches_role(job_title: str, target_role: str | None) -> bool:
    """Ensure off-title postings (e.g., AI Data Science in Data Engineer search) do not skew salary stats."""
    if not target_role or not job_title:
        return True

    target_all_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9+#.]+", target_role) if len(t) > 1]
    title_lower = job_title.lower()
    title_all_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9+#.]+", job_title)}

    # Enforce role-function compatibility when target_role specifies a discipline noun
    target_groups = {
        grp for grp, words in TITLE_FUNCTION_GROUPS.items() if any(w in target_all_tokens for w in words)
    }
    if target_groups:
        title_groups = {
            grp for grp, words in TITLE_FUNCTION_GROUPS.items() if title_all_tokens & words
        }
        if not (target_groups & title_groups):
            return False

    role_tokens = [t for t in target_all_tokens if t not in TITLE_GENERIC_TOKENS]
    if not role_tokens:
        return True

    matched_tokens = [tok for tok in role_tokens if _token_matches_title(tok, title_lower)]
    if len(role_tokens) <= 3:
        return len(matched_tokens) == len(role_tokens)

    # For longer role names (>3 non-generic tokens), require core specialty/skill tokens + >=2/3 match
    core_tokens = [tok for tok in role_tokens if tok in CORE_SPECIALTY_TOKENS] or [role_tokens[0]]
    if not all(_token_matches_title(tok, title_lower) for tok in core_tokens):
        return False
    min_required = max(2, (len(role_tokens) * 2 + 2) // 3)
    return len(matched_tokens) >= min_required


def extract_salary_midpoint(job: JobPosting, currency: str = "USD") -> float | None:
    """Return valid positive midpoint (or single bound), rejecting extreme spreads and unit mismatches."""
    s_min = job.salary_min if (job.salary_min is not None and job.salary_min > 0) else None
    s_max = job.salary_max if (job.salary_max is not None and job.salary_max > 0) else None
    midpoint: float | None = None
    if s_min is not None and s_max is not None:
        if s_min > s_max:
            s_min, s_max = s_max, s_min
        if (s_max / s_min) > MAX_SALARY_SPREAD_RATIO:
            return None
        midpoint = (s_min + s_max) / 2.0
    elif s_min is not None:
        midpoint = s_min
    elif s_max is not None:
        midpoint = s_max

    if midpoint is None:
        return None
    min_annual = MIN_ANNUAL_SALARY_BY_CURRENCY.get(currency.upper(), 15_000.0)
    if midpoint < min_annual:
        return None
    return midpoint


def _is_suspicious_low_salary(
    job: JobPosting,
    midpoint: float,
    currency: str,
    target_role: str | None,
) -> bool:
    """Detect implausibly low midpoints for senior/lead/staff/executive postings."""
    is_senior_plus = bool(SENIOR_LEVEL_TITLE_RE.search(job.title or "")) or bool(
        target_role and SENIOR_LEVEL_TITLE_RE.search(target_role)
    )
    if not is_senior_plus:
        return False
    threshold = SENIOR_LOW_SALARY_THRESHOLD.get(currency.upper(), 45_000.0)
    return midpoint < threshold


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
    suspicious_low_count = 0

    for job in jobs:
        if not _title_matches_role(job.title, target_role):
            missing_count += 1
            continue
        midpoint = extract_salary_midpoint(job, currency=currency)
        if midpoint is None:
            missing_count += 1
            continue
        if _is_suspicious_low_salary(job, midpoint, currency, target_role):
            suspicious_low_count += 1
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
            suspicious_low_count=0,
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
        suspicious_low_count=suspicious_low_count,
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
    recency_15_30d = 0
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
            elif age_days <= 30.0:
                recency_15_30d += 1
            else:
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
        recency_15_30d=recency_15_30d,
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

    # 4. Flag suspiciously low salaries for senior/lead roles
    if salary.suspicious_low_count > 0:
        low_thresh = SENIOR_LOW_SALARY_THRESHOLD.get(salary.currency.upper(), 45_000.0)
        warnings.append(
            f"{salary.suspicious_low_count} senior/lead salary figure(s) appear suspiciously low "
            f"(< {salary.currency} {low_thresh:,.0f}); possible monthly rate, junior level, or unit mismatch."
        )

    # 5. Fetch reliability factor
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
        # Guardrail: cap at LOW (<=0.40) when zero valid salaries exist; never report HIGH when sparse/small
        if salary.total_with_salary == 0:
            raw_score = min(raw_score, 0.40)
        elif employer_disclosure_rate < 0.30 or volume.deduped_count < 20 or salary.median is None:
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
    currency: str = "USD",
) -> list[dict[str, Any]]:
    """Select representative postings (preferring role-matched listings with valid reported salaries)."""
    ranked = sorted(
        jobs,
        key=lambda j: (
            int(_title_matches_role(j.title, target_role)),
            int(extract_salary_midpoint(j, currency=currency) is not None and not j.salary_is_predicted),
            int(extract_salary_midpoint(j, currency=currency) is not None),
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


def normalize_currency_code(currency: str | None) -> str | None:
    """Normalize a currency name or 3-letter ISO code into a supported FX currency."""
    if not currency:
        return None
    cleaned = currency.strip().lower()
    if cleaned in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[cleaned]
    upper = cleaned.upper()
    return upper if upper in FX_RATES_PER_USD else None


def convert_salary_currency(
    salary: SalaryStats,
    target_currency: str | None,
) -> tuple[SalaryStats, str | None]:
    """Convert SalaryStats into target_currency using indicative FX rates, preserving native_currency."""
    norm_target = normalize_currency_code(target_currency)
    source_currency = salary.currency.upper()
    if (
        not norm_target
        or norm_target == source_currency
        or norm_target not in FX_RATES_PER_USD
        or source_currency not in FX_RATES_PER_USD
    ):
        return salary, None

    fx_rate = FX_RATES_PER_USD[norm_target] / FX_RATES_PER_USD[source_currency]

    def _scale(val: float | None) -> float | None:
        return round(val * fx_rate, 2) if val is not None else None

    new_p25 = _scale(salary.p25)
    new_p75 = _scale(salary.p75)
    new_iqr = round(new_p75 - new_p25, 2) if (new_p25 is not None and new_p75 is not None) else None

    converted = salary.model_copy(
        update={
            "currency": norm_target,
            "native_currency": source_currency,
            "fx_rate_applied": round(fx_rate, 6),
            "min": _scale(salary.min),
            "p10": _scale(salary.p10),
            "p25": new_p25,
            "median": _scale(salary.median),
            "mean": _scale(salary.mean),
            "p75": new_p75,
            "p90": _scale(salary.p90),
            "max": _scale(salary.max),
            "iqr": new_iqr,
            "reported_median": _scale(salary.reported_median),
        }
    )
    note = (
        f"Compensation converted from native {source_currency} to preferred {norm_target} "
        f"(indicative FX rate: 1 {source_currency} = {fx_rate:.4f} {norm_target})."
    )
    return converted, note


def run_market_analytics(
    jobs: list[JobPosting | dict[str, Any]],
    total_api_count: int = 0,
    fetched_count: int | None = None,
    country: str = "us",
    fetch_errors: list[str] | None = None,
    reference_time: datetime | None = None,
    target_role: str | None = None,
    preferred_currency: str | None = None,
) -> MarketAnalytics:
    """Run the complete deterministic analytics pipeline over deduped job postings."""
    parsed_jobs = [
        j if isinstance(j, JobPosting) else JobPosting.model_validate(j) for j in jobs
    ]
    norm_country = normalize_country_code(country)
    native_currency = COUNTRY_CURRENCY.get(norm_country, "USD")

    salary = compute_salary_stats(parsed_jobs, currency=native_currency, target_role=target_role)
    volume = compute_volume_metrics(
        parsed_jobs,
        total_api_count=total_api_count,
        fetched_count=fetched_count if fetched_count is not None else len(parsed_jobs),
        reference_time=reference_time,
    )
    confidence = compute_confidence(salary, volume, fetch_errors=fetch_errors)
    salary, fx_note = convert_salary_currency(salary, preferred_currency)
    if fx_note and salary.total_with_salary > 0:
        confidence.warnings.append(fx_note)

    sample_postings = _select_sample_postings(
        parsed_jobs, limit=5, target_role=target_role, currency=native_currency
    )

    return MarketAnalytics(
        salary=salary,
        volume=volume,
        confidence=confidence,
        sample_postings=sample_postings,
    )