from pydantic import BaseModel, Field


class QueryExplainRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="SQL statement to explain.")


class QueryExplainResponse(BaseModel):
    explanation: str
    business_explanation: str | None = None
    tables: list[str]
    tables_used: list[str] | None = None
    columns: list[str]
    columns_used: list[str] | None = None
    filters: list[str]
    joins: list[str]
    aggregations: list[str]
    operation: str
    sorting: list[str] | None = None
    limits: list[str] | None = None
