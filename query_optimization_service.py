from __future__ import annotations

import re
from dataclasses import dataclass
from collections import Counter


@dataclass
class OptimizationResult:
    optimized_sql: str
    optimization_score: int
    issues: list[str]
    recommendations: list[str]


def _has_limit(sql: str) -> bool:
    return bool(re.search(r"\blimit\b", sql, flags=re.IGNORECASE))


def optimize_sql(sql: str) -> OptimizationResult:
    issues: list[str] = []
    recommendations: list[str] = []
    score = 100
    optimized_sql = sql.strip()
    lowered = optimized_sql.lower()

    if re.search(r"select\s+\*", sql, flags=re.IGNORECASE):
        issues.append("SELECT * detected")
        recommendations.append("Select only required columns.")
        score -= 20

    if re.search(r"\border\s+by\b", sql, flags=re.IGNORECASE) and not re.search(r"\blimit\b", sql, flags=re.IGNORECASE):
        issues.append("ORDER BY without LIMIT")
        recommendations.append("Remove ORDER BY unless sorted output is required.")
        score -= 10

    if not _has_limit(sql) and re.search(r"^\s*select\b", sql, flags=re.IGNORECASE):
        issues.append("Missing LIMIT")
        recommendations.append("Add LIMIT to constrain large result sets.")
        score -= 15

    if re.search(r"\bjoin\b.*\bjoin\b", sql, flags=re.IGNORECASE | re.DOTALL):
        issues.append("Potential redundant joins")
        recommendations.append("Review joins for duplication and unused tables.")
        score -= 10

    if re.search(r"\bfrom\b[^;]+,\s*[^;]+", sql, flags=re.IGNORECASE | re.DOTALL):
        issues.append("Possible Cartesian join")
        recommendations.append("Use explicit JOIN conditions instead of comma joins.")
        score -= 20

    if re.search(r"\bwhere\b.*(\bor\b|\band\b).*(\bor\b|\band\b)", sql, flags=re.IGNORECASE | re.DOTALL):
        issues.append("Possibly inefficient predicates")
        recommendations.append("Simplify repeated or broad predicates.")
        score -= 10

    if re.search(r"\b(seq scan|full table scan)\b", sql, flags=re.IGNORECASE):
        issues.append("Full table scan risk")
        recommendations.append("Add filtering columns or indexes where appropriate.")
        score -= 20

    if re.search(r"\bWHERE\b", sql, flags=re.IGNORECASE) and re.search(r"\bLIKE\s+'%.*%'\b", sql, flags=re.IGNORECASE):
        issues.append("Leading-wildcard predicate")
        recommendations.append("Avoid leading wildcards where possible; consider indexed predicates.")
        score -= 10

    if re.search(r"\bin\s*\([^)]{80,}\)", sql, flags=re.IGNORECASE | re.DOTALL):
        issues.append("Large IN clause detected")
        recommendations.append("Consider joining against a temporary set or filtering earlier.")
        score -= 10

    if re.search(r"\bjoin\b", lowered) and not re.search(r"\bon\b", lowered):
        issues.append("JOIN without ON clause")
        recommendations.append("Add JOIN predicates to avoid accidental cross joins.")
        score -= 20

    if re.search(r"\bdistinct\b", lowered):
        issues.append("DISTINCT detected")
        recommendations.append("Remove DISTINCT if the join path already guarantees uniqueness.")
        score -= 5

    if lowered.count("distinct") > 1:
        issues.append("Repeated DISTINCT detected")
        recommendations.append("Keep only one DISTINCT clause if deduplication is required.")
        score -= 5

    if re.search(r"\bover\s*\(", lowered):
        issues.append("Window function detected")
        recommendations.append("Review window function partitioning and ordering for selectivity.")
        score -= 10

    if not re.search(r"\blimit\b", lowered) and lowered.startswith("select"):
        issues.append("Missing LIMIT")
        recommendations.append("Add LIMIT to constrain large result sets.")
        score -= 15

    if re.search(r"\bjoin\b", lowered):
        join_count = len(re.findall(r"\bjoin\b", lowered))
        if join_count > 2:
            issues.append("Multiple joins detected")
            recommendations.append("Remove unused joins or denormalize the access pattern if appropriate.")
            score -= 10

    if lowered.count("order by") > 1:
        issues.append("Repeated ORDER BY detected")
        recommendations.append("Retain only the final ORDER BY clause for the result set.")
        score -= 5

    if re.search(r"\bselect\b.*\bfrom\b.*\bselect\b", lowered, flags=re.DOTALL):
        issues.append("Nested query detected")
        score -= 10
        recommendations.append("Review subqueries for possible flattening.")

    score = max(0, min(100, score))
    return OptimizationResult(
        optimized_sql=optimized_sql,
        optimization_score=score,
        issues=list(dict.fromkeys(issues)),
        recommendations=list(dict.fromkeys(recommendations)),
    )
