from datetime import datetime

from pydantic import BaseModel, ConfigDict


class QueryHistoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    prompt: str
    generated_sql: str | None
    status: str
    execution_status: str
    risk_level: str
    tenant_id: str | None = None
    created_at: datetime
