"""TypedDict AgentState and Pydantic v2 schemas for Talent Market Scout."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class ParsedQuery(BaseModel):
    """Structured representation of a talent market research request."""

    role: str = Field(
        default="",
        description="Primary normalized job title or role (e.g., 'Senior Machine Learning Engineer').",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Additional required skills or focus keywords (e.g., ['PyTorch', 'LLM']).",
    )
    location: str | None = Field(
        default=None,
        description="City, metro, or region filter (e.g., 'Austin, TX' or 'London'). None means country-wide.",
    )
    country: str = Field(
        default="",
        description="Two-letter Adzuna country code (e.g., 'us', 'gb', 'ca', 'au', 'de', 'in'). Empty string if unspecified.",
    )
    remote_only: bool = Field(
        default=False,
        description="True if the user specifically asked for remote roles.",
    )
    seniority: Literal[
        "entry",
        "mid",
        "senior",
        "staff",
        "lead",
        "executive",
        "unspecified",
    ] = Field(default="unspecified")
    employment_type: Literal[
        "full_time",
        "part_time",
        "contract",
        "permanent",
        "unspecified",
    ] = Field(default="unspecified")
    max_days_old: int = Field(default=30, ge=1, le=90)
    results_per_query: int = Field(default=25, ge=5, le=50)
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Reasons the request may need user clarification before searching.",
    )
    is_job_query: bool = Field(
        default=True,
        description="True if input asks about hiring/job markets/roles/salaries; False for greetings or off-topic chat.",
    )
    off_topic_reason: str | None = Field(
        default=None,
        description="Short explanation when is_job_query is False.",
    )
    requested_currency: str | None = Field(
        default=None,
        description="Explicit 3-letter ISO currency requested for display (e.g., 'USD', 'INR', 'GBP', 'EUR').",
    )
    remember_preference: bool = Field(
        default=False,
        description="True if user asked to remember/persist a currency, country, or work-mode preference.",
    )


class UserPreferences(BaseModel):
    """Long-term user preferences persisted across runs via LangGraph Store."""

    preferred_currency: str | None = Field(default=None)
    preferred_country: str | None = Field(default=None)
    preferred_location: str | None = Field(default=None)
    remote_only: bool | None = Field(default=None)


class SearchQuerySpec(BaseModel):
    """Single planned Adzuna API query."""

    label: str = Field(..., description="Short identifier for this query variant.")
    country: str = Field(default="us", description="Adzuna country code.")
    what: str = Field(..., description="Search terms for job title/description.")
    where: str | None = Field(default=None, description="Location query string.")
    results_per_page: int = Field(default=25, ge=1, le=50)
    max_days_old: int = Field(default=30, ge=1, le=90)
    full_time: bool | None = Field(default=None)
    permanent: bool | None = Field(default=None)
    contract: bool | None = Field(default=None)
    page: int = Field(default=1, ge=1, le=10)


class SearchPlan(BaseModel):
    """Multi-query plan for gathering comprehensive market data."""

    rationale: str = Field(..., description="Why these query variants were chosen.")
    queries: list[SearchQuerySpec] = Field(default_factory=list, min_length=1, max_length=4)


class JobPosting(BaseModel):
    """Normalized job posting returned by Adzuna (or mock fixtures)."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unspecified"
    country: str = "us"
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None
    created: str | None = None
    description: str = ""
    redirect_url: str | None = None
    is_remote: bool = False
    source_query: str = ""


class NamedCount(BaseModel):
    """Frequency entry with share of deduped postings."""

    name: str
    count: int
    share: float


class SalaryStats(BaseModel):
    """Deterministic compensation statistics."""

    currency: str = "USD"
    native_currency: str | None = None
    fx_rate_applied: float | None = None
    reported_count: int = 0
    predicted_count: int = 0
    total_with_salary: int = 0
    missing_count: int = 0
    suspicious_low_count: int = 0
    coverage_ratio: float = 0.0
    min: float | None = None
    p10: float | None = None
    p25: float | None = None
    median: float | None = None
    mean: float | None = None
    p75: float | None = None
    p90: float | None = None
    max: float | None = None
    iqr: float | None = None
    reported_median: float | None = None


class VolumeMetrics(BaseModel):
    """Deterministic hiring volume, composition, and skill demand metrics."""

    total_api_count: int = 0
    fetched_count: int = 0
    deduped_count: int = 0
    duplicate_count: int = 0
    duplicate_rate: float = 0.0
    remote_count: int = 0
    remote_share: float = 0.0
    recency_7d: int = 0
    recency_14d: int = 0
    recency_15_30d: int = 0
    recency_30d_plus: int = 0
    contract_time_breakdown: dict[str, int] = Field(default_factory=dict)
    contract_type_breakdown: dict[str, int] = Field(default_factory=dict)
    top_companies: list[NamedCount] = Field(default_factory=list)
    top_locations: list[NamedCount] = Field(default_factory=list)
    top_categories: list[NamedCount] = Field(default_factory=list)
    top_skills: list[NamedCount] = Field(default_factory=list)


class ConfidenceAssessment(BaseModel):
    """Deterministic data-quality and sample confidence assessment."""

    score: float = Field(..., ge=0.0, le=1.0)
    level: Literal["high", "medium", "low"]
    factors: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class MarketAnalytics(BaseModel):
    """Complete deterministic analytics payload."""

    salary: SalaryStats
    volume: VolumeMetrics
    confidence: ConfidenceAssessment
    sample_postings: list[dict[str, Any]] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Structured narrative synthesis strictly grounded in MarketAnalytics."""

    headline: str
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill", "Unavailable"] = Field(
        default="Competitive",
        description="Overall hiring difficulty rating.",
    )
    executive_summary: str
    compensation_insights: list[str] = Field(default_factory=list)
    demand_and_hiring_signals: list[str] = Field(default_factory=list)
    skill_and_employer_landscape: list[str] = Field(default_factory=list)
    caveats_and_confidence: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    raw_query: str
    user_clarification: str | None
    clarification_attempts: int
    needs_clarification: bool
    out_of_scope: bool
    clarifying_question: str | None
    parsed_query: dict[str, Any] | None
    user_preferences: dict[str, Any] | None
    search_plan: dict[str, Any] | None
    effective_location: str | None
    retry_count: int
    raw_jobs: list[dict[str, Any]]
    deduped_jobs: list[dict[str, Any]]
    total_market_count: int
    fetch_errors: list[str]
    fatal_error: bool
    analytics: dict[str, Any] | None
    brief_structured: dict[str, Any] | None
    brief_markdown: str
    brief_json: dict[str, Any] | None
    trace: Annotated[list[str], operator.add]