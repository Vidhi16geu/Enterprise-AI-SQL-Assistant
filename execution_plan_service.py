from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session


@dataclass
class ExecutionPlanResult:
    plan_text: str
    node_types: list[str]
    cost: float | None
    estimated_rows: int | None
    actual_rows: int | None
    execution_time_ms: float | None
    recommendations: list[str]


def analyze_execution_plan(db: Session, sql: str, analyze: bool = False) -> ExecutionPlanResult:
    prefix = "EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " if analyze else "EXPLAIN "
    plan_text = ""
    node_types: list[str] = []
    cost = None
    estimated_rows = None
    actual_rows = None
    execution_time_ms = None
    recommendations: list[str] = []

    try:
        result = db.execute(text(f"{prefix}{sql}"))
        plan_text = "\n".join(str(row[0]) for row in result.fetchall())
        lower = plan_text.lower()
        node_types = []
        if "seq scan" in lower or "sequential scan" in lower:
            node_types.append("sequential scan")
        if "index scan" in lower:
            node_types.append("index scan")
        if "bitmap scan" in lower:
            node_types.append("bitmap scan")
        if "hash join" in lower:
            node_types.append("hash join")
        if "nested loop" in lower:
            node_types.append("nested loop")
        if "merge join" in lower:
            node_types.append("merge join")
        cost_match = re.search(r"cost=([0-9.]+)\.\.([0-9.]+)", lower)
        if cost_match:
            cost = float(cost_match.group(2))
        rows_match = re.search(r"rows=(\d+)", lower)
        if rows_match:
            estimated_rows = int(rows_match.group(1))
        actual_rows_match = re.search(r"actual rows=(\d+)", lower)
        if actual_rows_match:
            actual_rows = int(actual_rows_match.group(1))
        time_match = re.search(r"execution time: ([0-9.]+) ms", lower)
        if time_match:
            execution_time_ms = float(time_match.group(1))
        if "seq scan" in lower:
            recommendations.append("Consider an index or more selective predicate.")
        if "nested loop" in lower:
            recommendations.append("Review join selectivity and join order.")
        if "hash join" in lower:
            recommendations.append("Ensure join keys are indexed when appropriate.")
    except Exception:
        recommendations.append("Execution plan unavailable for this statement.")

    return ExecutionPlanResult(
        plan_text=plan_text,
        node_types=node_types,
        cost=cost,
        estimated_rows=estimated_rows,
        actual_rows=actual_rows,
        execution_time_ms=execution_time_ms,
        recommendations=recommendations,
    )
