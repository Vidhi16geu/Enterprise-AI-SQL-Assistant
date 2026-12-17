from __future__ import annotations

import re
from dataclasses import dataclass


ROLE_TABLE_ACCESS = {
    "guest": {"public"},
    "employee": {"employees", "departments", "orders"},
    "analyst": {"employees", "customers", "products", "departments", "suppliers", "inventory", "orders"},
    "manager": {"employees", "customers", "products", "departments", "suppliers", "inventory", "orders", "payroll"},
    "hr": {"employees", "departments", "payroll"},
    "admin": {"*"},
}

ROLE_OPERATION_ACCESS = {
    "guest": {"SELECT"},
    "employee": {"SELECT"},
    "analyst": {"SELECT"},
    "manager": {"SELECT"},
    "hr": {"SELECT"},
    "admin": {"SELECT", "INSERT", "UPDATE", "DELETE"},
}

SENSITIVE_TABLE_KEYWORDS = {"payroll", "audit_logs", "pii_mapping", "refresh_tokens"}


@dataclass
class AccessCheckResult:
    allowed: bool
    blocked_reason: str | None
    blocked_tables: list[str]


def _referenced_tables(sql: str) -> list[str]:
    tables = re.findall(r"\b(?:FROM|JOIN|INTO|UPDATE|DELETE\s+FROM)\s+([A-Za-z_][A-Za-z0-9_\.]*)", sql, flags=re.IGNORECASE)
    return list(dict.fromkeys(table.split(".")[-1].lower() for table in tables))


def can_access_sql(role: str, sql: str) -> AccessCheckResult:
    role_key = role.lower()
    stripped = sql.strip()
    operation = stripped.split(None, 1)[0].upper() if stripped else "UNKNOWN"
    if operation == "WITH":
        operation = "SELECT"
    allowed_operations = ROLE_OPERATION_ACCESS.get(role_key, {"SELECT"})
    if operation not in allowed_operations and "*" not in allowed_operations:
        return AccessCheckResult(False, "Operation not permitted for this role.", [])

    if role_key == "admin":
        return AccessCheckResult(True, None, [])

    cte_names = {
        match.group(1).lower()
        for match in re.finditer(r"\bwith\s+([A-Za-z_][A-Za-z0-9_]*)\s+as\s*\(", sql, flags=re.IGNORECASE)
    }
    tables = [table for table in _referenced_tables(sql) if table not in cte_names]
    if not tables:
        return AccessCheckResult(True, None, [])

    allowed_tables = ROLE_TABLE_ACCESS.get(role_key, set())
    blocked_tables = []
    for table in tables:
        if table in SENSITIVE_TABLE_KEYWORDS and role_key != "admin":
            blocked_tables.append(table)
            continue
        if "*" not in allowed_tables and table not in allowed_tables:
            blocked_tables.append(table)

    if blocked_tables:
        return AccessCheckResult(False, f"Role '{role}' cannot access one or more referenced tables.", blocked_tables)

    return AccessCheckResult(True, None, [])
