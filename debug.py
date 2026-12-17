from __future__ import annotations

import importlib.util

from fastapi import APIRouter

from app.core.config import settings
from app.services.llm_sql_service import OLLAMA_MODEL

router = APIRouter()


@router.get("/llm")
def llm_debug() -> dict[str, object]:
    return {
        "ollama_installed": importlib.util.find_spec("ollama") is not None,
        "model": OLLAMA_MODEL,
        "llm_enabled": bool(settings.ENABLE_LLM_FALLBACK),
        "threshold": float(settings.LLM_CONFIDENCE_THRESHOLD),
        "generation_source": "llm" if settings.ENABLE_LLM_FALLBACK else "deterministic",
        "sample_sql": "SELECT * FROM employees LIMIT 5;",
    }
