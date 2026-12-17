from pydantic import BaseModel, Field


class QueryValidationRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="SQL statement to validate before execution.")


class QueryValidationResponse(BaseModel):
    valid: bool
    risk_level: str
    errors: list[str]
    warnings: list[str]
    optimization_suggestions: list[str]
    blocked: bool
