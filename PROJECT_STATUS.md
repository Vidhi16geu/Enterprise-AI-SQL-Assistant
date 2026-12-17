# Project Status

## Completed Features
- Deterministic SQL generation remains the primary execution path.
- API responses include `generation_source` and it reports either `deterministic` or `llm`.
- A dedicated LLM SQL service module exists, but it only generates candidate SQL and does not execute queries.
- LLM fallback is configured behind `ENABLE_LLM_FALLBACK`.
- Existing authentication and RBAC code were not modified for this work.

## Deterministic SQL Capabilities
- Core deterministic routing is still in place for the existing SQL branches.
- The backend continues to generate SQL for the established prompt families, including joins, set operations, grouping, aggregations, ranking, and other existing deterministic paths.
- Common SQL intents are handled deterministically first.
- The phase 4 deterministic test suite currently passes.

## Analytics Branch Status
- Analytics branch logic still exists in the SQL generation service.
- Deterministic routing covers common analytics intents first.
- The long-tail and ambiguous natural-language variations are expected to flow to LLM fallback when confidence is below threshold and fallback is enabled.

## LLM Integration Status
- The LLM integration code has been added and is gated by `ENABLE_LLM_FALLBACK`.
- The LLM path is not the active SQL generator.
- `generate_sql_with_llm()` exists in `backend/app/services/llm_sql_service.py`.
- The fallback path is intended for uncommon or ambiguous prompts after deterministic routing declines confidence.

## Modified Files
- `backend/app/services/sql_generation_service.py`
- `backend/app/services/llm_sql_service.py`
- `backend/app/core/config.py`
- `backend/app/api/v1/endpoints/queries.py`
- `backend/app/schemas/query_generation.py`
- `PROJECT_STATUS.md`

## Known Issues
- Deterministic routing intentionally does not aim for full synonym coverage.
- Ambiguous or uncommon natural-language prompts may still fall back to the LLM path when confidence is low and fallback is enabled.
- The fallback path depends on Ollama availability and on the LLM candidate passing validation.

## Next Implementation Steps
- Keep deterministic routing focused on the common intents already covered.
- Use LLM fallback for the long tail of natural-language variations.
- Re-run the backend pytest suite after any future routing or validation changes.
