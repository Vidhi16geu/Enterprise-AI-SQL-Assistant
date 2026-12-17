from pydantic import BaseModel, Field


class QueryImpactRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="SQL statement to analyze before execution.")


class QueryImpactResponse(BaseModel):
    estimated_rows: int
    estimated_cost: float
    risk_level: str
    risk_score: int = 0
    warnings: list[str]
    tables_affected: list[str]
    operation_type: str
    notes: list[str] = Field(default_factory=list, description="Optional analyzer notes for future optimization features.")
    execution_plan: str | None = None
    execution_plan_summary: dict | None = None
