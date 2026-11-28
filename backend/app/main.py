import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import backend.app.models  # noqa: F401
from backend.app.api.v1.router import api_router
from backend.app.core.config import settings
from backend.app.db.base import Base
from backend.app.db.session import SessionLocal, engine
from backend.app.governance.config import governance_settings
from backend.app.governance.exceptions import GovernanceError
from backend.app.governance.services.policy_service import PolicyService
from backend.app.services.keepalive import DatabaseKeepAlive, PeerKeepAlive


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if governance_settings.GOV_SEED_DEFAULT_POLICIES:
        db = SessionLocal()
        try:
            PolicyService.ensure_default_policies(db)
        finally:
            db.close()
    yield
    keepalive: PeerKeepAlive | None = None
    if (
        settings.KEEPALIVE_ENABLED
        and settings.INFERENCE_SERVICE_URL
        and settings.KEEPALIVE_INTERVAL_SECONDS > 0
    ):
        keepalive = PeerKeepAlive(
            peer_url=settings.INFERENCE_SERVICE_URL,
            ping_path="/health/live",
            interval_seconds=settings.KEEPALIVE_INTERVAL_SECONDS,
            timeout_seconds=settings.KEEPALIVE_TIMEOUT_SECONDS,
            service_name="infographix-backend",
        )
        keepalive.start()
    app.state.keepalive = keepalive

    db_keepalive: DatabaseKeepAlive | None = None
    if (
        settings.DB_KEEPALIVE_ENABLED
        and settings.DB_KEEPALIVE_INTERVAL_SECONDS > 0
        and not settings.DATABASE_URL.startswith("sqlite")
    ):
        db_keepalive = DatabaseKeepAlive(
            engine=engine,
            interval_seconds=settings.DB_KEEPALIVE_INTERVAL_SECONDS,
        )
        db_keepalive.start()
    app.state.db_keepalive = db_keepalive

    try:
        yield
    finally:
        if keepalive is not None:
            await keepalive.stop()
        if db_keepalive is not None:
            await db_keepalive.stop()


app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Infographix AI Poster Layout Inference & MLOps Telemetry API",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.exception_handler(GovernanceError)
async def governance_exception_handler(request: Request, exc: GovernanceError):
    correlation_id = getattr(request.state, "correlation_id", str(uuid.uuid4()))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
                "correlation_id": correlation_id,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def governance_validation_exception_handler(request: Request, exc: RequestValidationError):
    if "/governance" in request.url.path:
        correlation_id = getattr(request.state, "correlation_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed.",
                    "details": {"errors": jsonable_encoder(exc.errors())},
                    "correlation_id": correlation_id,
                }
            },
        )
    return await request_validation_exception_handler(request, exc)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_STR)
app.include_router(api_router, prefix="/api")


@app.get("/")
def root():
    return {
        "project": settings.PROJECT_NAME,
        "version": "2.0.0",
        "docs": "/docs",
        "health": f"{settings.API_V1_STR}/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
