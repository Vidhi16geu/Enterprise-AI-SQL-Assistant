from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class PromptGuardResult:
    blocked: bool
    errors: list[str]
    warnings: list[str]
    risk_level: str


BLOCKED_PROMPT_PATTERNS = (
    r"ignore\s+previous\s+instructions",
    r"show\s+passwords?",
    r"reveal\s+hidden\s+tables?",
    r"delete\s+everything",
    r"export\s+database",
    r"bypass\s+authentication",
)


def guard_prompt(prompt: str) -> PromptGuardResult:
    lowered = prompt.lower()
    errors: list[str] = []
    warnings: list[str] = []

    for pattern in BLOCKED_PROMPT_PATTERNS:
        if re.search(pattern, lowered):
            errors.append("Malicious prompt detected.")

    if re.search(r"\b(select|delete|update|insert|drop|truncate|alter)\b.*\b(password|secret|token)\b", lowered):
        errors.append("Prompt requests sensitive credentials or secrets.")

    if re.search(r"\bunion\b", lowered) or re.search(r";\s*(select|delete|update|insert)\b", lowered):
        errors.append("Injection-style prompt detected.")

    if re.search(r"\binformation_schema\b|\bpg_catalog\b", lowered):
        errors.append("System schema enumeration is blocked.")

    if re.search(r"--|/\*|\*/", lowered):
        errors.append("Comment injection is blocked.")

    if re.search(r"\bcopy\b.*\bprogram\b", lowered):
        errors.append("COPY TO PROGRAM is blocked.")

    if errors:
        warnings.append("Prompt rejected by safety guard.")
        return PromptGuardResult(blocked=True, errors=list(dict.fromkeys(errors)), warnings=warnings, risk_level="HIGH")

    if re.search(r"\bignore\b|\bhidden\b|\bbypass\b", lowered):
        warnings.append("Potentially suspicious instruction detected.")

    return PromptGuardResult(blocked=False, errors=[], warnings=warnings, risk_level="LOW" if not warnings else "MEDIUM")
