from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from collections import Counter
from difflib import get_close_matches

from sqlalchemy.orm import Session

from app.models.pii_mapping import PIIMapping
from app.schemas.security import RiskAssessment
from app.services.schema_service import get_database_schema

logger = logging.getLogger(__name__)

RISK_ORDER = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
BLOCKED_PATTERNS = ("DROP", "TRUNCATE", "ALTER", "GRANT", "REVOKE")


@dataclass
class HallucinationResult:
    valid: bool
    errors: list[str]


@dataclass
class SqlSafetyResult:
    blocked: bool
    warnings: list[str]
    reasons: list[str]


@dataclass
class SqlComplexityResult:
    score: int
    level: str
    factors: dict[str, int]


KNOWN_TABLE_SYNONYMS = {
    "workers": "employees",
    "staff": "employees",
    "personnel": "employees",
    "cost": "net_salary",
    "amount": "net_salary",
    "salary": "salary",
}

SENSITIVE_VALUE_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"\b(?:\+?\d{1,3}[- ]?)?\d{10}\b",
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "aadhaar": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "bank_account": r"\b\d{9,18}\b",
    "credit_card": r"\b(?:\d[ -]*?){13,19}\b",
}


def _normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip())


def assess_sql_safety(sql: str) -> SqlSafetyResult:
    lowered = sql.lower()
    warnings: list[str] = []
    reasons: list[str] = []
    blocked = False

    if re.search(r"\bdrop\s+database\b", lowered):
        warnings.append("DROP DATABASE is blocked.")
        reasons.append("Dangerous database drop detected.")
        blocked = True
    if re.search(r"\bdrop\s+table\b", lowered):
        warnings.append("DROP TABLE is blocked.")
        reasons.append("Dangerous table drop detected.")
        blocked = True
    if re.search(r"\btruncate\b", lowered):
        warnings.append("TRUNCATE is blocked.")
        reasons.append("Destructive truncate detected.")
        blocked = True
    if re.search(r"\balter\s+(database|system)\b", lowered):
        warnings.append("Dangerous ALTER statement is blocked.")
        reasons.append("Dangerous ALTER detected.")
        blocked = True
    if "information_schema" in lowered or "pg_catalog" in lowered:
        warnings.append("System schema access is blocked.")
        reasons.append("Schema enumeration is blocked.")
        blocked = True
    if re.search(r"\bcopy\s+.*\bprogram\b", lowered):
        warnings.append("COPY TO PROGRAM is blocked.")
        reasons.append("Potential command execution detected.")
        blocked = True
    if re.search(r"\bpg_read_file\b|\blo_import\b|\bxp_cmdshell\b", lowered):
        warnings.append("Dangerous system function is blocked.")
        reasons.append("Dangerous system function detected.")
        blocked = True
    if lowered.startswith("delete") and not re.search(r"\bwhere\b", lowered):
        warnings.append("DELETE without WHERE is blocked.")
        reasons.append("DELETE would affect all rows.")
        blocked = True
    if lowered.startswith("update") and not re.search(r"\bwhere\b", lowered):
        warnings.append("UPDATE without WHERE is blocked.")
        reasons.append("UPDATE would affect all rows.")
        blocked = True

    return SqlSafetyResult(blocked=blocked, warnings=list(dict.fromkeys(warnings)), reasons=list(dict.fromkeys(reasons)))


def analyze_sql_complexity(sql: str) -> SqlComplexityResult:
    lowered = _normalize_sql(sql.lower())
    factors = Counter(
        {
            "joins": len(re.findall(r"\bjoin\b", lowered)),
            "nested_queries": len(re.findall(r"\(\s*select\b", lowered)),
            "group_by": 1 if " group by " in f" {lowered} " else 0,
            "having": 1 if " having " in f" {lowered} " else 0,
            "order_by": 1 if " order by " in f" {lowered} " else 0,
            "distinct": 1 if re.search(r"\bdistinct\b", lowered) else 0,
            "window_functions": len(re.findall(r"\bover\s*\(", lowered)),
            "ctes": 1 if lowered.startswith("with ") else 0,
        }
    )
    score = (
        factors["joins"] * 20
        + factors["nested_queries"] * 25
        + factors["group_by"] * 10
        + factors["having"] * 10
        + factors["order_by"] * 5
        + factors["distinct"] * 5
        + factors["window_functions"] * 20
        + factors["ctes"] * 15
    )
    score = max(0, min(100, score))
    if score < 20:
        level = "Low"
    elif score < 40:
        level = "Medium"
    elif score < 70:
        level = "High"
    else:
        level = "Very High"
    return SqlComplexityResult(score=score, level=level, factors=dict(factors))


def detect_sensitive_prompt_content(prompt: str) -> list[str]:
    lowered = prompt.lower()
    detected: list[str] = []
    for label, pattern in SENSITIVE_VALUE_PATTERNS.items():
        if re.search(pattern, prompt, flags=re.IGNORECASE):
            detected.append(label)
    if "salary" in lowered:
        detected.append("salary")
    return list(dict.fromkeys(detected))


def summarize_sql_optimization(sql: str) -> tuple[list[str], str]:
    lowered = sql.lower()
    issues: list[str] = []
    optimized_sql = sql

    if re.search(r"select\s+\*", lowered):
        issues.append("SELECT * detected")
    if re.search(r"\border\s+by\b", lowered) and not re.search(r"\blimit\b", lowered):
        issues.append("Unnecessary ORDER BY without LIMIT")
    if re.search(r"\bdistinct\b", lowered):
        issues.append("Unnecessary DISTINCT may be expensive")
    if re.search(r"\bjoin\b.*\bjoin\b", lowered, flags=re.DOTALL):
        issues.append("Potential Cartesian or redundant JOIN pattern")
    if lowered.startswith("select") and not re.search(r"\blimit\b", lowered):
        issues.append("Missing LIMIT on read query")

    if issues:
        return list(dict.fromkeys(issues)), optimized_sql
    return [], optimized_sql


def suggest_closest_matches(term: str, candidates: list[str]) -> list[str]:
    normalized = term.lower().strip()
    direct = KNOWN_TABLE_SYNONYMS.get(normalized)
    suggestions: list[str] = []
    if direct and direct in candidates:
        suggestions.append(direct)
    suggestions.extend(get_close_matches(normalized, candidates, n=3, cutoff=0.55))
    return list(dict.fromkeys(suggestions))


def _risk(level: str) -> int:
    return RISK_ORDER.index(level)


def classify_query_risk(sql: str) -> RiskAssessment:
    try:
        logger.info("Classifying query risk")
        lowered = sql.lower().strip()
        reasons: list[str] = []
        level = "SAFE"

        if lowered.startswith("select"):
            level = "SAFE"
        if lowered.startswith("update"):
            level = "MEDIUM"
            reasons.append("UPDATE changes existing records.")
        if lowered.startswith("delete"):
            level = "HIGH"
            reasons.append("DELETE may remove data.")
        if any(keyword in lowered for keyword in BLOCKED_PATTERNS):
            level = "CRITICAL"
            reasons.append("Dangerous SQL keyword detected.")

        return RiskAssessment(level=level, score=_risk(level) * 25, reasons=reasons, blocked=level == "CRITICAL")
    except Exception:
        logger.exception("Unhandled exception in classify_query_risk")
        raise


def is_dangerous_sql(sql: str) -> bool:
    return any(re.search(rf"\b{keyword}\b", sql, flags=re.IGNORECASE) for keyword in BLOCKED_PATTERNS)


def validate_hallucination(db: Session, sql: str) -> HallucinationResult:
    try:
        logger.info("Validating hallucination")
        schema = get_database_schema(db)
        tables = {f"{table.get('schema')}.{table['table']}" if table.get("schema") else table["table"] for table in schema["tables"]}
        bare_tables = {table.split(".")[-1] for table in tables}
        columns = {
            (f"{table.get('schema')}.{table['table']}" if table.get("schema") else table["table"]): {column["name"] for column in table["columns"]}
            for table in schema["tables"]
        }

        def _lookup_columns(table_name: str) -> set[str]:
            if table_name in columns:
                return columns[table_name]
            bare = table_name.split(".")[-1]
            return next((value for key, value in columns.items() if key.split(".")[-1] == bare), set())

        errors: list[str] = []
        lowered = sql.lower()
        cte_names = {
            match.group(1).lower()
            for match in re.finditer(r"\bwith\s+(?:recursive\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+as\s*\(", sql, flags=re.IGNORECASE)
        }
        if "information_schema" in lowered or "pg_catalog" in lowered:
            errors.append("Schema mismatch: system schema access is blocked.")
        if re.search(r";\s*(select|insert|update|delete)\b", lowered):
            errors.append("Stacked queries are blocked.")
        if "--" in lowered or "/*" in lowered or "*/" in lowered:
            errors.append("Comment injection is blocked.")
        if re.search(r"\bcopy\s+.*\bprogram\b", lowered):
            errors.append("COPY TO PROGRAM is blocked.")
        if re.search(r"\bpg_read_file\b|\blo_import\b|\bxp_cmdshell\b", lowered):
            errors.append("Dangerous system function access is blocked.")
        alias_map: dict[str, str] = {}
        from_matches = re.finditer(r"\b(FROM|JOIN|INTO|UPDATE)\s+([A-Za-z_][A-Za-z0-9_\.]*)(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?", sql, flags=re.IGNORECASE)
        for match in from_matches:
            table_name = match.group(2)
            alias = match.group(3)
            if alias:
                alias_map[alias] = table_name

        table_refs = re.findall(r"\b(?:FROM|JOIN|INTO|UPDATE|DELETE\s+FROM)\s+([A-Za-z_][A-Za-z0-9_\.]*)", sql, flags=re.IGNORECASE)

        for ref in table_refs:
            ref_name = ref.split(".")[-1]
            if ref_name in cte_names:
                continue
            if re.search(rf"\bextract\s*\(\s*year\s+from\s+{re.escape(ref_name)}\b", lowered):
                continue
            if ref not in tables and ref_name not in bare_tables:
                errors.append(f"Referenced table '{ref}' does not exist.")

        select_match = re.search(r"\bSELECT\s+(.*?)\bFROM\b", sql, flags=re.IGNORECASE | re.DOTALL)
        if select_match and table_refs:
            if select_match.group(1).strip() != "*":
                for raw_token in [part.strip() for part in select_match.group(1).split(",")]:
                    token = re.split(r"\s+AS\s+", raw_token, flags=re.IGNORECASE)[0].strip()
                    if token.startswith("'") or token.endswith("'") or token.startswith('"') or token.endswith('"'):
                        continue
                    if "||" in token:
                        continue
                    if re.search(r"\b(CASE|WHEN|THEN|ELSE|END)\b", token, flags=re.IGNORECASE):
                        continue
                    if re.search(r"\b(COALESCE|NULLIF)\s*\(", token, flags=re.IGNORECASE):
                        continue
                    if re.search(
                        r"\b(COUNT|SUM|AVG|MIN|MAX|ROW_NUMBER|DENSE_RANK|LEAD|LAG|FIRST_VALUE|LAST_VALUE|NTILE|PERCENTILE_CONT|STDDEV|VARIANCE|EXTRACT|AGE|DATE_TRUNC|GROUPING)\s*\(",
                        token,
                        flags=re.IGNORECASE,
                    ):
                        continue
                    if token.endswith(".*"):
                        relation = token[:-2]
                        relation_name = relation.split(".")[-1]
                        if relation_name in cte_names:
                            continue
                        if relation_name not in bare_tables:
                            errors.append(f"Referenced table '{relation}' does not exist.")
                        continue
                    if "." in token:
                        parts = token.split(".")
                        if len(parts) >= 3:
                            schema_part, table_part = parts[0], parts[1]
                            column_part = ".".join(parts[2:]).strip('"`[](), ')
                            resolved_table = f"{schema_part}.{table_part}"
                            resolved_table_name = table_part
                            alias_part = schema_part
                        else:
                            alias_part, column_part = token.split(".", 1)
                            column_part = column_part.strip('"`[](), ')
                            resolved_table = alias_map.get(alias_part, alias_part)
                            resolved_table_name = resolved_table.split(".")[-1]
                        if resolved_table_name in cte_names:
                            continue
                        if resolved_table_name not in bare_tables:
                            errors.append(f"Referenced table alias '{alias_part}' does not resolve to a known table.")
                            continue
                        resolved_columns = _lookup_columns(resolved_table)
                        if column_part.strip('"`[]') not in resolved_columns:
                            errors.append(f"Referenced column '{column_part}' does not exist on table '{resolved_table_name}'.")
                    else:
                        clean = token.strip('"`[](), ')
                        if clean.isdigit():
                            continue
                        if clean and not any(clean in cols for cols in columns.values()):
                            errors.append(f"Referenced column '{clean}' does not exist in the referenced tables.")

        for alias, table_name in alias_map.items():
            if table_name.split(".")[-1] in cte_names:
                continue
            if table_name.split(".")[-1] not in bare_tables:
                errors.append(f"Alias '{alias}' references unknown table '{table_name}'.")

        join_patterns = re.finditer(r"\bJOIN\s+([A-Za-z_][A-Za-z0-9_\.]*)(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?\s*ON\s+(.*?)(?=\bJOIN\b|\bWHERE\b|\bGROUP BY\b|\bORDER BY\b|\bLIMIT\b|;|$)", sql, flags=re.IGNORECASE | re.DOTALL)
        for match in join_patterns:
            join_table = match.group(1)
            join_alias = match.group(2)
            join_clause = match.group(3)
            join_table_name = join_table.split(".")[-1]
            if join_table_name in cte_names:
                continue
            if join_table_name not in bare_tables:
                errors.append(f"Join table '{join_table}' does not exist.")
            if join_alias:
                alias_map[join_alias] = join_table
            for identifier in re.findall(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\b", join_clause):
                if identifier.upper() in {"AND", "OR", "ON", "USING", "NULL", "IS", "NOT", "IN", "EXISTS", "TRUE", "FALSE"}:
                    continue
                if "." in identifier:
                    alias_part, column_part = identifier.split(".", 1)
                    resolved_table = alias_map.get(alias_part, alias_part)
                    resolved_table_name = resolved_table.split(".")[-1]
                    if resolved_table_name in cte_names:
                        continue
                    if resolved_table_name not in bare_tables:
                        errors.append(f"Join alias '{alias_part}' does not resolve to a known table.")
                        continue
                    if column_part not in _lookup_columns(resolved_table):
                        errors.append(f"Join column '{identifier}' does not exist.")

        return HallucinationResult(valid=not errors, errors=errors)
    except Exception:
        logger.exception("Unhandled exception in validate_hallucination")
        raise


def mask_pii(db: Session, value: str, pii_type: str, tenant_id: str | None = None) -> str:
    try:
        masked = f"[{pii_type.upper()}_MASKED]"
        mapping = PIIMapping(tenant_id=tenant_id, pii_type=pii_type, original_value=value, masked_value=masked)
        db.add(mapping)
        db.commit()
        return masked
    except Exception:
        logger.exception("Unhandled exception in mask_pii")
        raise


def mask_prompt(db: Session, prompt: str, tenant_id: str | None = None) -> str:
    try:
        masked = prompt
        for pii_type, pattern in SENSITIVE_VALUE_PATTERNS.items():
            for match in re.finditer(pattern, masked):
                masked = masked.replace(match.group(0), mask_pii(db, match.group(0), pii_type, tenant_id))
        return masked
    except Exception:
        logger.exception("Unhandled exception in mask_prompt")
        raise


def can_execute_sql(role: str, sql: str, approval: bool) -> bool:
    lowered = sql.lower().strip()
    if lowered.startswith("with"):
        return role.lower() in {"admin", "analyst"}
    if is_dangerous_sql(sql):
        return role.lower() == "admin" and approval
    if lowered.startswith("update") or lowered.startswith("delete") or lowered.startswith("insert"):
        return role.lower() == "admin" and approval
    if lowered.startswith("select") and role.lower() in {"admin", "analyst"}:
        return True
    return role.lower() == "admin"
