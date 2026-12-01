"""Shared request plumbing and low-cardinality metrics."""
import asyncio
from datetime import datetime, timezone
import json
import os
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
import httpx
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

ROLE = os.getenv("ROLE", "gateway")
INSTANCE = os.getenv("HOSTNAME", ROLE)
BUCKETS = (.005, .01, .025, .05, .1, .25, .5, .75, 1, 1.5, 2, 3, 5, 8, 15, 30, 60, 120)
REQUESTS = Counter("rag_requests", "Completed requests", ["service", "route", "status"])
LATENCY = Histogram("rag_request_seconds", "Request duration", ["service", "route"], buckets=BUCKETS)
STAGE = Histogram("rag_stage_seconds", "Duration per RAG stage", ["stage"], buckets=BUCKETS)
TOKENS = Counter("rag_llm_tokens", "Provider reported tokens", ["direction", "use"])
COST = Counter("rag_llm_estimated_usd", "Estimated provider spend in USD", ["use"])
INDEXED = Counter("rag_ingested", "Indexing events", ["unit", "outcome"])
HITS = Histogram("rag_retrieved_chunks", "Candidates above minimum score", buckets=(0, 1, 3, 5, 10))
OUTCOMES = Counter("rag_query_outcomes", "Completed query decisions", ["outcome", "mode"])
VECTOR_COUNT = Gauge("rag_qdrant_vector_count", "Exact vector count in active collection")
UPSTREAM = Counter("rag_upstream_failures", "Failed outbound attempts", ["service", "dependency", "reason"])

def log(event: str, **fields):
    print(json.dumps(dict(timestamp=datetime.now(timezone.utc).isoformat(),
                          service=ROLE, instance=INSTANCE, event=event, **fields)), flush=True)

def create_app(lifespan):
    app = FastAPI(title=f"Policy RAG | {ROLE}", lifespan=lifespan,
                  docs_url="/docs" if ROLE == "gateway" else None,
                  redoc_url=None, openapi_url="/openapi.json" if ROLE == "gateway" else None)

    @app.get("/livez", include_in_schema=False)
    async def live():
        return {"status": "live"}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        path = request.url.path
        if path in {"/metrics", "/livez", "/readyz"}:
            return await call_next(request)
        upstream_id = request.headers.get("x-request-id", "")
        trusted = ROLE != "gateway" and len(upstream_id) == 32 and all(c in "0123456789abcdef" for c in upstream_id)
        request.state.request_id = upstream_id if trusted else uuid4().hex
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            log("unhandled_error", request_id=request.state.request_id, error=type(exc).__name__)
            response = JSONResponse({"detail": "Internal processing error"}, 500)
        elapsed = perf_counter() - started
        route = getattr(request.scope.get("route"), "path", "other")
        REQUESTS.labels(ROLE, route, str(response.status_code)).inc()
        LATENCY.labels(ROLE, route).observe(elapsed)
        response.headers["x-request-id"] = request.state.request_id
        response.headers["x-serving-instance"] = INSTANCE
        log("request", request_id=request.state.request_id, route=route,
            status=response.status_code, duration_ms=round(elapsed * 1000, 2))
        return response

    return app

async def outbound(client, method, url, *, dependency, request_id="", attempts=2, **kwargs):
    """Retry transient failures only. Provider calls have their own retry policy."""
    headers = {"x-request-id": request_id, **kwargs.pop("headers", {})}
    for attempt in range(attempts):
        try:
            response = await client.request(method, url, headers=headers, **kwargs)
            if response.status_code not in {429, 502, 503, 504} or (response.status_code == 429 and attempts == 1 and dependency != "llm"):
                return response
            reason = str(response.status_code)
        except httpx.RequestError as exc:
            reason = type(exc).__name__
        UPSTREAM.labels(ROLE, dependency, reason).inc()
        log("upstream_failure", request_id=request_id, dependency=dependency, error=reason, attempt=attempt+1)
        if attempt + 1 < attempts:
            await asyncio.sleep(.12 * (attempt + 1))
    raise HTTPException(503, f"{dependency} temporarily unavailable")

async def rpc(request, dependency, path, payload):
    url = os.environ[dependency.upper() + "_URL"]
    result = await outbound(request.app.state.http, "POST", url + path, dependency=dependency,
                            request_id=request.state.request_id, attempts=1, json=payload)
    if result.status_code == 429:
        raise HTTPException(429, f"{dependency} overloaded")
    if result.is_error:
        raise HTTPException(503, f"{dependency} failed")
    return result.json()
