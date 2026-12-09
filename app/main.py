import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from app.controllers import health_controller, resume_controller, dispatch_controller, analytics_controller, rag_controller

logger = logging.getLogger("interview-agent.http")
logging.basicConfig(level=logging.INFO, format="%(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # LiveKit Agent worker is started by start.sh (or as a separate Render worker service).
    # Do NOT spawn it here — doing so would create a duplicate worker process,
    # doubling memory usage and opening a second internal HTTP port.
    logger.info("FastAPI startup complete. LiveKit worker managed externally.")
    yield
    logger.info("FastAPI shutdown.")



app = FastAPI(
    title="Resume Normalization Agent API",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Why: Allow the React frontend (localhost:5173) to call /rag/* directly on the public /kb page.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_logging_middleware(request: Request, call_next):
    # Why: Attaching a correlation ID to every request makes production debugging across services traceable.
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Request-ID"] = req_id
    logger.info(json.dumps({
        "event": "http_request",
        "request_id": req_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "duration_ms": duration_ms,
    }))
    return response

app.include_router(health_controller.router)
app.include_router(resume_controller.router)
app.include_router(dispatch_controller.router)
app.include_router(analytics_controller.router)
app.include_router(rag_controller.router)
