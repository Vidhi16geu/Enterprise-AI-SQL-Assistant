from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
import re
from collections import OrderedDict

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.services.query_impact_service import analyze_query_impact
from app.services.query_validation_service import validate_query
from app.core.config import settings
from app.services.security_service import assess_sql_safety, analyze_sql_complexity
from app.services.execution_plan_service import analyze_execution_plan
from app.services.role_policy_service import can_access_sql
from app.services.semantic_cache_service import build_semantic_key, get_semantic_cache, set_semantic_cache

logger = logging.getLogger(__name__)

ALLOWED_OPERATIONS = {"SELECT", "INSERT", "UPDATE", "DELETE"}
NEVER_EXECUTE_PATTERNS = (
    r"\bDROP\s+DATABASE\b",
    r"\bDROP\s+TABLE\b",
    r"\bTRUNCATE\b",
    r"\bALTER\s+DATABASE\b",
    r"\bALTER\s+SYSTEM\b",
)

_QUERY_CACHE: OrderedDict[str, tuple[float, "QueryExecutionResult"]] = OrderedDict()
_QUERY_CACHE_LOCK = Lock()


@dataclass
class QueryExecutionResult:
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
    preview: dict | None = None
    execution_plan: str | None = None
    execution_plan_summary: dict | None = None
    confidence_breakdown: dict[str, float] | None = None


def _extract_operation(sql: str) -> str:
    match = re.match(r"^\s*(SELECT|INSERT|UPDATE|DELETE)\b", sql, flags=re.IGNORECASE)
    return match.group(1).upper() if match else "UNKNOWN"


def _safe_to_execute(sql: str) -> bool:
    return not any(re.search(pattern, sql, flags=re.IGNORECASE) for pattern in NEVER_EXECUTE_PATTERNS)


def _paginate_select(sql: str, page: int, page_size: int) -> str:
    offset = (page - 1) * page_size
    if re.search(r"\blimit\b", sql, flags=re.IGNORECASE) or re.search(r"\boffset\b", sql, flags=re.IGNORECASE):
        return sql.rstrip(";")
    return f"{sql.rstrip(';')}\nLIMIT {page_size} OFFSET {offset}"


def _cache_key(sql: str, page: int, page_size: int, tenant_id: str | None) -> str:
    normalized = re.sub(r"\s+", " ", sql.strip().lower())
    return f"{tenant_id or 'public'}::{page}::{page_size}::{normalized}"


def _get_cached_result(key: str) -> QueryExecutionResult | None:
    now = datetime.now(timezone.utc).timestamp()
    with _QUERY_CACHE_LOCK:
        cached = _QUERY_CACHE.get(key)
        if not cached:
            return None
        expires_at, result = cached
        if expires_at < now:
            _QUERY_CACHE.pop(key, None)
            return None
        _QUERY_CACHE.move_to_end(key)
        return result


def _store_cached_result(key: str, result: QueryExecutionResult) -> None:
    expires_at = datetime.now(timezone.utc).timestamp() + settings.QUERY_CACHE_TTL_SECONDS
    with _QUERY_CACHE_LOCK:
        _QUERY_CACHE[key] = (expires_at, result)
        while len(_QUERY_CACHE) > settings.QUERY_CACHE_MAX_ENTRIES:
            _QUERY_CACHE.popitem(last=False)


def _audit_query(db: Session, sql: str, result: QueryExecutionResult, user_id: int | None = None, tenant_id: str | None = None) -> None:
    try:
        plan_summary = getattr(result, "execution_plan_summary", None)
        db.execute(
            text(
                """
                INSERT INTO audit_logs (table_name, operation, performed_by, description)
                VALUES (:table_name, :operation, :performed_by, :description)
                """
            ),
            {
                "table_name": "query_execution",
                "operation": result.operation_type,
                "performed_by": str(user_id) if user_id is not None else "system",
                "description": (
                    f"tenant={tenant_id or 'public'}; rows={result.rows_returned}; blocked={result.blocked}; "
                    f"warnings={'; '.join(result.warnings) if result.warnings else 'none'}; "
                    f"risk={result.risk_level}; plan={plan_summary if plan_summary else 'none'}; sql={sql}"
                ),
            },
        )
        db.commit()
    except Exception:
        logger.exception("Failed to write query audit log")


def execute_query(
    db: Session,
    sql: str,
    page: int = 1,
    page_size: int = 50,
    approval: bool = False,
    tenant_id: str | None = None,
    user_id: int | None = None,
    role: str = "analyst",
) -> QueryExecutionResult:
    """
    Execute a SQL statement only after validation and impact analysis.

    The execution flow is intentionally staged so future transaction support can reuse
    the same preflight checks before opening write transactions.
    """

    validation = None
    impact = None
    start = perf_counter()
    safety = assess_sql_safety(sql)
    access = can_access_sql(role, sql)

    try:
        print("========================")
        print("Generated SQL:", sql)
        print("sql entering execute_query():", sql)
        print("Executing SQL:", sql)
        print("Complexity:", analyze_sql_complexity(sql).level)
        if safety.warnings:
            print("Safety warnings:", safety.warnings)
        logger.info("Executing SQL statement")

        if safety.blocked:
            blocked_result = QueryExecutionResult(
                success=False,
                execution_time_ms=0,
                rows_returned=0,
                rows_affected=0,
                columns=[],
                data=[],
                message="Query blocked by SQL safety guard.",
                operation_type=_extract_operation(sql),
                blocked=True,
                risk_level="HIGH",
                validation_errors=safety.reasons,
                warnings=safety.warnings,
                execution_plan=None,
                execution_plan_summary=None,
                confidence_breakdown=None,
            )
            _audit_query(db, sql, blocked_result, user_id=user_id, tenant_id=tenant_id)
            return blocked_result

        validation = validate_query(sql)
        logger.info("Validation complete valid=%s blocked=%s", validation.valid, validation.blocked)
        impact = analyze_query_impact(db, sql)
        logger.info("Impact analysis complete risk=%s", impact.risk_level)
        operation = _extract_operation(sql)
        if operation == "UNKNOWN" and re.match(r"^\s*WITH\b", sql, flags=re.IGNORECASE):
            operation = "SELECT"
        plan = analyze_execution_plan(db, sql, analyze=False)
        plan_preview = analyze_execution_plan(db, sql, analyze=True) if operation == "SELECT" and approval else None

        if not access.allowed:
            result_obj = QueryExecutionResult(
                success=False,
                execution_time_ms=0,
                rows_returned=0,
                rows_affected=0,
                columns=[],
                data=[],
                message=access.blocked_reason or "Role-based access denied.",
                operation_type=operation,
                blocked=True,
                risk_level="HIGH",
                validation_errors=validation.errors + ([f"Blocked tables: {', '.join(access.blocked_tables)}"] if access.blocked_tables else []),
                warnings=validation.warnings + impact.warnings,
                preview=None,
            )
            _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
            return result_obj

        # Hard safety gate: never allow destructive schema/database statements.
        if not _safe_to_execute(sql):
            result_obj = QueryExecutionResult(
                success=False,
                execution_time_ms=0,
                rows_returned=0,
                rows_affected=0,
                columns=[],
                data=[],
                message="Query blocked by safety policy.",
                operation_type=operation,
                blocked=True,
                risk_level="HIGH",
                validation_errors=validation.errors,
                warnings=validation.warnings + impact.warnings,
                execution_plan=None,
                execution_plan_summary=None,
                confidence_breakdown=None,
            )
            _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
            return result_obj

        # Supported operations only. This keeps the engine narrow and safe for demo usage.
        if operation not in ALLOWED_OPERATIONS:
            result_obj = QueryExecutionResult(
                success=False,
                execution_time_ms=0,
                rows_returned=0,
                rows_affected=0,
                columns=[],
                data=[],
                message="Unsupported SQL operation.",
                operation_type=operation,
                blocked=True,
                risk_level="HIGH",
                validation_errors=validation.errors + ["Unsupported SQL operation."],
                warnings=validation.warnings + impact.warnings,
            )
            _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
            return result_obj

        # Respect upstream validation and impact signals.
        if validation.blocked or impact.risk_level == "HIGH":
            if not approval:
                result_obj = QueryExecutionResult(
                    success=False,
                    execution_time_ms=0,
                    rows_returned=0,
                    rows_affected=0,
                    columns=[],
                    data=[],
                    message="Execution blocked due to validation or high risk.",
                    operation_type=operation,
                    blocked=True,
                    risk_level=impact.risk_level if impact.risk_level == "HIGH" else validation.risk_level,
                    validation_errors=validation.errors,
                    warnings=validation.warnings + impact.warnings,
                )
                _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
                return result_obj

        if operation in {"INSERT", "UPDATE", "DELETE"}:
            preview = {
                "rows_affected": impact.estimated_rows,
                "affected_tables": impact.tables_affected,
                "modified_columns": [],
                "risk_level": impact.risk_level,
                "notes": ["Preview only. Execution requires explicit approval."],
            }
            result_obj = QueryExecutionResult(
                success=False,
                execution_time_ms=int((perf_counter() - start) * 1000),
                rows_returned=0,
                rows_affected=impact.estimated_rows,
                columns=[],
                data=[],
                message="Preview generated. Write execution is deferred.",
                operation_type=operation,
                blocked=True,
                risk_level=impact.risk_level,
                validation_errors=validation.errors,
                warnings=validation.warnings + impact.warnings,
                preview=preview,
                execution_plan=None,
                execution_plan_summary=None,
                confidence_breakdown=None,
            )
            _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
            return result_obj

        if operation == "SELECT":
            semantic_key = build_semantic_key(sql, operation)
            semantic_cached = get_semantic_cache(semantic_key)
            if semantic_cached is not None:
                print("Semantic cache hit:", semantic_key)
                result_obj = QueryExecutionResult(**semantic_cached)
                _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
                return result_obj
            cache_key = _cache_key(sql, page, page_size, tenant_id)
            cached = _get_cached_result(cache_key)
            if cached is not None:
                print("Cache hit:", cache_key)
                _audit_query(db, sql, cached, tenant_id=tenant_id)
                return cached
            paginated_sql = _paginate_select(sql, page=page, page_size=page_size)
            print("sql after _paginate_select():", paginated_sql)
            print("Executing paginated SQL:", paginated_sql)
            print("Executed SQL:", paginated_sql)
            print("final SQL sent into db.execute(text(...)):", paginated_sql)
            result = db.execute(text(paginated_sql))
            columns = list(result.keys())
            rows = [dict(row._mapping) for row in result.fetchall()]
            print("Rows fetched:", len(rows))
            print("Returned columns:", columns)
            print("========================")
            logger.info("Rows fetched=%s", len(rows))

            execution_time_ms = int((perf_counter() - start) * 1000)
            confidence_breakdown = {
                "intent": 1.0,
                "schema": 0.95 if impact.tables_affected else 0.7,
                "sql": 0.95 if validation.valid else 0.5,
                "optimization": 0.9 if not plan.node_types or "sequential scan" not in plan.node_types else 0.7,
                "execution": 0.95 if plan.plan_text else 0.75,
            }
            confidence_breakdown["overall"] = round(sum(confidence_breakdown.values()) / len(confidence_breakdown), 2)
            result_obj = QueryExecutionResult(
                success=True,
                execution_time_ms=execution_time_ms,
                rows_returned=len(rows),
                rows_affected=0,
                columns=columns,
                data=rows,
                message="Query executed successfully",
                operation_type=operation,
                blocked=False,
                risk_level=impact.risk_level,
                validation_errors=validation.errors,
                warnings=validation.warnings + impact.warnings,
                preview=None,
                execution_plan=plan_preview.plan_text if plan_preview else plan.plan_text,
                execution_plan_summary={
                    "node_types": (plan_preview.node_types if plan_preview else plan.node_types),
                    "cost": (plan_preview.cost if plan_preview else plan.cost),
                    "estimated_rows": (plan_preview.estimated_rows if plan_preview else plan.estimated_rows),
                    "actual_rows": (plan_preview.actual_rows if plan_preview else plan.actual_rows),
                    "execution_time_ms": (plan_preview.execution_time_ms if plan_preview else plan.execution_time_ms),
                    "recommendations": (plan_preview.recommendations if plan_preview else plan.recommendations),
                },
                confidence_breakdown=confidence_breakdown,
            )
            _store_cached_result(cache_key, result_obj)
            set_semantic_cache(semantic_key, result_obj.__dict__)
            _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
            return result_obj

        # Non-SELECT statements are executed in a transaction boundary and committed.
        result = db.execute(text(sql))
        db.commit()
        rows_affected = result.rowcount if result.rowcount is not None else 0
        logger.info("Rows affected=%s", rows_affected)
        execution_time_ms = int((perf_counter() - start) * 1000)
        result_obj = QueryExecutionResult(
            success=True,
            execution_time_ms=execution_time_ms,
            rows_returned=0,
            rows_affected=rows_affected,
            columns=[],
            data=[],
            message="Query executed successfully",
            operation_type=operation,
            blocked=False,
            risk_level=impact.risk_level,
            validation_errors=validation.errors,
            warnings=validation.warnings + impact.warnings,
            preview=None,
            execution_plan=plan.plan_text,
            execution_plan_summary={
                "node_types": plan.node_types,
                "cost": plan.cost,
                "estimated_rows": plan.estimated_rows,
                "actual_rows": plan.actual_rows,
                "execution_time_ms": plan.execution_time_ms,
                "recommendations": plan.recommendations,
            },
            confidence_breakdown=None,
        )
        _audit_query(db, sql, result_obj, user_id=user_id, tenant_id=tenant_id)
        return result_obj
    except Exception as exc:
        logger.exception("Unhandled exception in execute_query")
        print("Execution exception:", exc)
        db.rollback()
        execution_time_ms = int((perf_counter() - start) * 1000)
        validation_errors = validation.errors if validation else [str(exc)]
        warnings = []
        if validation:
            warnings.extend(validation.warnings)
        if impact:
            warnings.extend(impact.warnings)
        return QueryExecutionResult(
            success=False,
            execution_time_ms=execution_time_ms,
            rows_returned=0,
            rows_affected=0,
            columns=[],
            data=[],
            message=f"Query execution failed: {exc}",
            operation_type=operation,
            blocked=True,
            risk_level="HIGH",
            validation_errors=validation_errors,
            warnings=warnings,
        )
