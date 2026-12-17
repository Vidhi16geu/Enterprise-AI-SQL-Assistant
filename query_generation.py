from pydantic import BaseModel, Field


class QueryGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Natural language query prompt.")


class QueryCandidate(BaseModel):
    generated_sql: str
    explanation: str
    confidence_score: float
    estimated_cost: float
    complexity: str
    risk_level: str
    optimization_notes: list[str] = Field(default_factory=list)


class QueryGenerateResponse(BaseModel):
    generated_sql: str
    generation_source: str = "deterministic"
    alternatives: list[str]
    tables: list[str]
    columns: list[str]
    confidence_score: float
    ambiguity: bool
    intent: str
    suggestions: list[str] = Field(default_factory=list)
    plan_reasoning: str | None = None
    complexity_level: str | None = None
    complexity_score: int | None = None
    safety_warnings: list[str] = Field(default_factory=list)
    confidence_breakdown: dict[str, float] | None = None
    prompt_guard_errors: list[str] = Field(default_factory=list)
    prompt_guard_warnings: list[str] = Field(default_factory=list)
    matched_branch: str | None = None
    candidates: list[QueryCandidate] = Field(default_factory=list)
