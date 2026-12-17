from pydantic import BaseModel, Field


class QueryExecuteRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="SQL statement to execute after validation and impact analysis.")
    page: int = Field(default=1, ge=1, description="Page number for SELECT pagination.")
    page_size: int = Field(default=50, ge=1, le=500, description="Number of rows to fetch per page.")
    approval: bool = Field(
        default=False,
        description="Set to true to explicitly approve execution of blocked or high-risk queries.",
    )
    tenant_id: str | None = None


class QueryExecuteResponse(BaseModel):
    success: bool
    execution_time_ms: int
    rows_returned: int
    rows_affected: int
    columns: list[str]
    data: list[dict]
    message: str
    operation_type: str
    blocked: bool
    risk_level: str
    validation_errors: list[str]
    warnings: list[str]
    risk_score: int = 0
    preview: dict | None = None
    execution_plan: str | None = None
    execution_plan_summary: dict | None = None
    confidence_breakdown: dict[str, float] | None = None
