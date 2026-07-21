"""Domain model for the Sentinel pipeline.

Everything that flows between stages is a typed pydantic model. Detectors emit
`AnomalySignal`s, the ensemble collapses them into `Anomaly`s, and the recommender
turns each `Anomaly` into a `Recommendation` with a euro figure attached.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


class AnomalyType(StrEnum):
    GHOST_LICENCE = "ghost_licence"        # active access retained by an offboarded user
    IDLE_SEATS = "idle_seats"              # paying for seats nobody opens
    SHADOW_IT = "shadow_it"                # unsanctioned signup, outside SSO
    PRIVILEGE_DRIFT = "privilege_drift"    # admin scope beyond least-privilege baseline
    REDUNDANT_TOOL = "redundant_tool"      # two tools doing the same job


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DiscoverySource(StrEnum):
    API = "api"        # native provider API (Google Workspace, Entra, ...)
    AGENT = "agent"    # browser-based discovery agent scraping the admin console


class GrantStatus(StrEnum):
    ACTIVE = "active"
    OFFBOARDED = "offboarded"


# --------------------------------------------------------------------------- #
# Raw inputs
# --------------------------------------------------------------------------- #
class AppRecord(BaseModel):
    """One SaaS application as seen across the stack."""

    app_id: str
    name: str
    vendor: str | None = None
    category: str = "uncategorised"
    monthly_cost: float = Field(ge=0)
    seats_purchased: int = Field(ge=0)
    seats_active_30d: int = Field(ge=0)
    has_sso: bool = True
    discovered_via: DiscoverySource = DiscoverySource.API
    renewal_date: date | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def utilisation(self) -> float:
        if self.seats_purchased == 0:
            return 0.0
        return round(self.seats_active_30d / self.seats_purchased, 4)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cost_per_seat(self) -> float:
        if self.seats_purchased == 0:
            return 0.0
        return round(self.monthly_cost / self.seats_purchased, 2)


class IdentityGrant(BaseModel):
    """A single user's access to a single app. Powers the identity-level detectors."""

    user_id: str
    email: str
    app_id: str
    role: str = "member"
    is_admin: bool = False
    status: GrantStatus = GrantStatus.ACTIVE
    last_active: datetime | None = None
    offboarded_at: datetime | None = None
    source: DiscoverySource = DiscoverySource.API


class StackSnapshot(BaseModel):
    """The full input to a scan: the app inventory plus every identity grant."""

    apps: list[AppRecord]
    grants: list[IdentityGrant] = Field(default_factory=list)

    def grants_for(self, app_id: str) -> list[IdentityGrant]:
        return [g for g in self.grants if g.app_id == app_id]


# --------------------------------------------------------------------------- #
# Pipeline outputs
# --------------------------------------------------------------------------- #
class AnomalySignal(BaseModel):
    """A raw vote from one detector. Multiple signals may target the same app."""

    detector: str
    app_id: str
    anomaly_type: AnomalyType | None = None
    score: float = Field(ge=0, le=1)
    evidence: dict[str, object] = Field(default_factory=dict)


class Anomaly(BaseModel):
    anomaly_type: AnomalyType
    app_id: str
    app_name: str
    score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    monthly_waste: float = Field(ge=0)
    evidence: dict[str, object] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def severity(self) -> Severity:
        if self.score >= 0.80:
            return Severity.CRITICAL
        if self.score >= 0.60:
            return Severity.HIGH
        if self.score >= 0.40:
            return Severity.MEDIUM
        return Severity.LOW


class Recommendation(BaseModel):
    anomaly: Anomaly
    action: str
    rationale: str
    monthly_savings: float = Field(ge=0)
    priority: int = 0
    explanation_source: str = "template"  # "llm" once the explainer has run

    @computed_field  # type: ignore[prop-decorator]
    @property
    def annual_savings(self) -> float:
        return round(self.monthly_savings * 12, 2)


class ScanResult(BaseModel):
    scanned_apps: int
    anomalies: list[Anomaly]
    recommendations: list[Recommendation]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_monthly_savings(self) -> float:
        return round(sum(r.monthly_savings for r in self.recommendations), 2)
