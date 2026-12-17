from pydantic import BaseModel, Field


class QueryOptimizationRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="Generated SQL statement to analyze.")


class QueryOptimizationResponse(BaseModel):
    optimized_sql: str
    optimization_score: int
    issues: list[str]
    recommendations: list[str]
