from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from time import time

from app.core.config import settings


@dataclass
class SemanticCacheEntry:
    key: str
    value: dict
    expires_at: float


_CACHE: dict[str, SemanticCacheEntry] = {}
_LOCK = Lock()


def normalize_semantic_prompt(prompt: str) -> str:
    lowered = prompt.lower().strip()
    lowered = re.sub(r"\b(five|5)\b", "5", lowered)
    lowered = re.sub(r"\b(top|display|list|show|return)\b", "show", lowered)
    lowered = re.sub(r"\b(most expensive|highest|top)\b", "top", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered


def build_semantic_key(prompt: str, intent: str = "SELECT") -> str:
    return f"{intent.upper()}::{normalize_semantic_prompt(prompt)}"


def get_semantic_cache(key: str) -> dict | None:
    now = time()
    with _LOCK:
        entry = _CACHE.get(key)
        if not entry:
            return None
        if entry.expires_at < now:
            _CACHE.pop(key, None)
            return None
        return entry.value


def set_semantic_cache(key: str, value: dict) -> None:
    expires_at = time() + settings.QUERY_CACHE_TTL_SECONDS
    with _LOCK:
        _CACHE[key] = SemanticCacheEntry(key=key, value=value, expires_at=expires_at)
        if len(_CACHE) > settings.QUERY_CACHE_MAX_ENTRIES:
            oldest_key = min(_CACHE.values(), key=lambda item: item.expires_at).key
            _CACHE.pop(oldest_key, None)
