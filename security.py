from pydantic import BaseModel, Field


class RiskAssessment(BaseModel):
    level: str
    score: int
    reasons: list[str] = Field(default_factory=list)
    blocked: bool = False


class AuditSummary(BaseModel):
    queries_today: int
    blocked_queries: int
    high_risk_queries: int
    failed_validations: int
    active_users: int
