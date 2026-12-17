from fastapi import APIRouter

from app.api.v1.endpoints import auth, health, users, schema, queries, history, security, intelligence, debug

api_router = APIRouter()
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(schema.router, prefix="/schema", tags=["schema"])
api_router.include_router(queries.router, prefix="/query", tags=["queries"])
api_router.include_router(queries.router, prefix="/queries", tags=["queries"])
api_router.include_router(history.router, prefix="/history", tags=["history"])
api_router.include_router(security.router, prefix="/security", tags=["security"])
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(intelligence.router, prefix="/intelligence", tags=["intelligence"])
api_router.include_router(debug.router, prefix="/debug", tags=["debug"])
