from __future__ import annotations

import logging
import re
import traceback
from dataclasses import dataclass

import ollama
import httpx

from app.schemas.schema import TableInfo
from app.services.query_validation_service import validate_query
from app.services.schema_service import get_database_schema
from app.services.security_service import assess_sql_safety, validate_hallucination

logger = logging.getLogger(__name__)

OLLAMA_MODEL = "qwen2.5-coder:3b"
OLLAMA_TIMEOUT_SECONDS = 60.0


@dataclass
class LLMGenerationResult:
    generated_sql: str
    explanation: str
    confidence_score: float
    alternatives: list[str]
    tables: list[str]
    columns: list[str]
    candidates: list[dict[str, object]]
    provider: str


def _normalize_sql(sql: str) -> str:
    cleaned = sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned


def _build_schema_text(schema: dict[str, object]) -> tuple[list[str], list[str]]:
    tables = schema.get("tables", []) or []
    table_lines: list[str] = []
    table_names: list[str] = []

    for table in tables:
        table_name = table.get("table", "")
        schema_name = table.get("schema")
        qualified_name = f"{schema_name + '.' if schema_name else ''}{table_name}"
        table_names.append(qualified_name)

        columns = table.get("columns", []) or []
        column_names = [column.get("name", "") for column in columns if column.get("name")]
        foreign_keys = table.get("foreign_keys", []) or []
        fk_lines: list[str] = []
        for foreign_key in foreign_keys:
            constrained = ", ".join(foreign_key.get("constrained_columns", []) or [])
            referred_schema = foreign_key.get("referred_schema")
            referred_table = foreign_key.get("referred_table", "")
            referred_columns = ", ".join(foreign_key.get("referred_columns", []) or [])
            target = f"{referred_schema + '.' if referred_schema else ''}{referred_table}.{referred_columns}"
            fk_lines.append(f"{constrained} -> {target}")

        lines = [qualified_name, f"  columns: {', '.join(column_names)}"]
        if fk_lines:
            lines.append(f"  foreign keys: {', '.join(fk_lines)}")
        table_lines.append("\n".join(lines))

    return table_names, table_lines


def _build_prompt(schema: dict[str, object], prompt: str) -> str:
    table_names, table_lines = _build_schema_text(schema)
    relationships = schema.get("relationships", []) or []
    relationship_lines: list[str] = []
    for relationship in relationships:
        source_table = relationship.get("source_table", "")
        target_table = relationship.get("target_table", "")
        source_columns = ", ".join(relationship.get("source_columns", []) or [])
        target_columns = ", ".join(relationship.get("target_columns", []) or [])
        relationship_lines.append(f"{source_table}.{source_columns} -> {target_table}.{target_columns}")

    return (
        "You are a SQL generation assistant.\n"
        "Generate one safe SQL statement that answers the user prompt.\n\n"
        f"User prompt:\n{prompt}\n\n"
        "Available tables:\n"
        + "\n".join(table_names)
        + "\n\nDatabase schema:\n"
        + "\n\n".join(table_lines)
        + ("\n\nForeign keys:\n" + "\n".join(relationship_lines) if relationship_lines else "")
        + "\n\nSQL generation rules:\n"
        + "\n".join(
            [
                "- Return ONLY SQL.",
                "- Do not explain.",
                "- Do not use markdown.",
                "- No ``` blocks.",
                "- No comments.",
                "- Use the provided schema only.",
                "- Prefer explicit column names.",
                "- Produce valid SQL for the database.",
            ]
        )
    )

def _call_ollama(prompt_text: str) -> str:
    print("Sending request to Ollama...")

    client = ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)
    try:
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt_text}],
        )
    except httpx.TimeoutException as exc:
        traceback.print_exc()
        raise TimeoutError(f"Ollama request timed out after {OLLAMA_TIMEOUT_SECONDS:.0f} seconds") from exc
    except Exception:
        traceback.print_exc()
        raise
    finally:
        client.close()
    print("Received response from Ollama.")
    message = response.get("message", {}) if isinstance(response, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    return _normalize_sql(str(content))


def _validate_sql(db, sql: str) -> tuple[bool, list[str]]:
    validation = validate_query(sql)
    if not validation.valid:
        return False, validation.errors
    security = assess_sql_safety(sql)
    if security.blocked:
        return False, list(security.warnings) or ["Security validation blocked the generated SQL."]
    hallucination = validate_hallucination(db, sql)
    if not hallucination.valid:
        return False, hallucination.errors
    return True, []


def generate_sql_with_llm(db, prompt: str, provider_name: str | None = None) -> LLMGenerationResult:
    print("\n==============================")
    print("CALLING OLLAMA")
    print("Prompt:", prompt)
    print("==============================\n")
    schema = get_database_schema(db)
    prompt_text = _build_prompt(schema, prompt)

    generated_sql = ""
    errors: list[str] = []
    for attempt in range(2):
        generated_sql = _call_ollama(prompt_text)
        print("Generated SQL:")
        print(generated_sql)
        valid, errors = _validate_sql(db, generated_sql)
        if valid:
            break
        print("LLM VALIDATION FAILED")
        print(errors)
        traceback.print_exc()

        logger.warning(
             "Ollama SQL validation failed on attempt %s: %s",
             attempt + 1,
             errors,
        )
    else:
        raise ValueError("; ".join(errors) if errors else "Unable to validate LLM-generated SQL.")

    tables = schema.get("tables", []) or []
    table_names: list[str] = []
    column_names: list[str] = []
    for table in tables:
        schema_name = table.get("schema")
        table_name = table.get("table", "")
        qualified_name = f"{schema_name + '.' if schema_name else ''}{table_name}"
        table_names.append(qualified_name)
        for column in table.get("columns", []) or []:
            name = column.get("name")
            if name:
                column_names.append(str(name))
    print("LLM SQL ACCEPTED")
    return LLMGenerationResult(
        generated_sql=generated_sql,
        explanation="Ollama SQL candidate produced by the local model.",
        confidence_score=0.9,
        alternatives=[generated_sql],
        tables=table_names,
        columns=list(dict.fromkeys(column_names)),
        candidates=[],
        provider="ollama",
    )
