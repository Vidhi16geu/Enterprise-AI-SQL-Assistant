from sqlalchemy.orm import Session

from app.models.query_history import QueryHistory


def list_for_user(db: Session, user_id: int, tenant_id: str | None = None) -> list[QueryHistory]:
    query = db.query(QueryHistory).filter(QueryHistory.user_id == user_id)
    if tenant_id is not None:
        query = query.filter(QueryHistory.tenant_id == tenant_id)
    return query.order_by(QueryHistory.created_at.desc()).all()


def create(db: Session, item: QueryHistory) -> QueryHistory:
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def count_today(db: Session) -> int:
    from datetime import datetime, time, timezone

    start_of_day = datetime.combine(datetime.now(timezone.utc).date(), time.min, tzinfo=timezone.utc)
    return db.query(QueryHistory).filter(QueryHistory.created_at >= start_of_day).count()


def count_by_status(db: Session, status: str) -> int:
    return db.query(QueryHistory).filter(QueryHistory.execution_status == status).count()


def count_by_risk(db: Session, risk_level: str) -> int:
    return db.query(QueryHistory).filter(QueryHistory.risk_level == risk_level).count()
