"""FastAPI entry point. ROLE determines the routes deployed in each container."""
import asyncio
from contextlib import asynccontextmanager
import hmac
import os
from time import perf_counter

from fastapi import HTTPException, Request
import httpx
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated

from .common import ROLE, INSTANCE, HITS, INDEXED, OUTCOMES, STAGE, VECTOR_COUNT, create_app, log, rpc
from .generate import abstain, generate
from .index import MODEL, QDRANT, chunks, clean, collection, db, document_filter, ensure_collection, points

MAX_PDF = 16 * 1024 * 1024
SIGN = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1500)]

@asynccontextmanager
async def lifespan(app):
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=32)
    async with httpx.AsyncClient(timeout=httpx.Timeout(38, connect=3, pool=2), limits=limits,
                                trust_env=os.getenv("TRUST_HTTP_PROXY", "0") == "1") as client:
        app.state.http = client
        app.state.slots = asyncio.Semaphore(int(os.getenv("MAX_INFLIGHT", "24")))
        if ROLE in {"embedding", "indexembed"}:
            from fastembed import TextEmbedding
            app.state.embedder = await asyncio.to_thread(
                TextEmbedding, MODEL, cache_dir=os.getenv("MODEL_CACHE", "/opt/model"),
                threads=int(os.getenv("MODEL_THREADS", "1")))
        log("ready")
        yield

app = create_app(lifespan)

class Config(BaseModel):
    chunk_size: int = Field(default=512)
    overlap: int = Field(default=10)
    def index(self):
        if self.chunk_size not in (256, 512, 1024) or self.overlap not in (0, 10, 20):
            raise HTTPException(422, "Allowed chunk sizes: 256, 512, 1024; overlaps: 0, 10, 20")
        return collection(self.chunk_size, self.overlap)

class Query(Config):
    question: SIGN
    top_k: int = Field(default=5, ge=1, le=10)

class Embed(BaseModel):
    items: list[Annotated[str, StringConstraints(min_length=1, max_length=15000)]] = Field(min_length=1, max_length=24)
    purpose: str = "query"

class Retrieve(Config):
    vector: list[float] = Field(min_length=1, max_length=4096)
    top_k: int = Field(ge=1, le=10)

class Generation(BaseModel):
    question: SIGN
    contexts: list[dict] = Field(max_length=10)

@asynccontextmanager
async def capacity(request):
    slots = request.app.state.slots
    try:
        await asyncio.wait_for(slots.acquire(), timeout=.25)
    except TimeoutError as exc:
        raise HTTPException(429, "Service busy, retry shortly", headers={"Retry-After": "1"}) from exc
    try:
        yield
    finally:
        slots.release()

def check_key(request, key_env, header):
    expected = os.getenv(key_env, "")
    if expected and not hmac.compare_digest(request.headers.get(header, "").encode(), expected.encode()):
        raise HTTPException(403, "Access denied")

async def check_dependency(client, url, label):
    try:
        response = await client.get(url, timeout=2)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"{label} unavailable") from exc

@app.get("/readyz")
async def ready(request: Request):
    client = request.app.state.http
    if ROLE in {"retrieval", "ingestion"}:
        await check_dependency(client, QDRANT + "/readyz", "qdrant")
    if ROLE == "gateway":
        checks = await asyncio.gather(*(readiness_probe(client, label)
                                        for label in ("embedding", "retrieval", "generation")))
        if not all(checks):
            raise HTTPException(503, "A query service is unavailable")
    if ROLE == "generation" and os.getenv("GEN_MODE", "live") == "live":
        if not os.getenv("LLM_API_KEY") and os.getenv("LLM_ALLOW_NO_KEY") != "1":
            raise HTTPException(503, "Configure LLM credentials")
    return dict(status="ready", service=ROLE)

async def readiness_probe(client, label):
    try:
        await check_dependency(client, os.environ[label.upper() + "_URL"] + "/readyz", label)
    except (HTTPException, KeyError):
        return False
    return True

if ROLE in {"embedding", "indexembed"}:
    def encode(embedder, items, purpose):
        import numpy as np
        prepared = []
        counts = []
        for text in items:
            segments = list(chunks(clean(text), 128, 0))
            if not segments:
                raise ValueError("No tokens")
            prepared.extend(segments)
            counts.append(len(segments))
        vectors = list(embedder.query_embed(prepared, batch_size=16) if purpose == "query"
                       else embedder.embed(prepared, batch_size=16))
        output = []
        offset = 0
        for n in counts:
            mean = np.mean(vectors[offset:offset+n], axis=0)
            output.append((mean / max(np.linalg.norm(mean), 1e-8)).tolist())
            offset += n
        return output

    @app.post("/embed")
    async def embed(body: Embed, request: Request):
        purpose = "index" if ROLE == "indexembed" else "query"
        if body.purpose != purpose:
            raise HTTPException(422, "Wrong embedding workload")
        async with capacity(request):
            with STAGE.labels(ROLE).time():
                vectors = await asyncio.to_thread(encode, app.state.embedder, body.items, purpose)
        return dict(vectors=vectors, instance=INSTANCE)

if ROLE == "retrieval":
    @app.post("/retrieve")
    async def retrieve(body: Retrieve, request: Request):
        name = body.index()
        request_id = request.state.request_id
        with STAGE.labels("retrieval").time():
            query = await db(app.state.http, "POST", f"/collections/{name}/points/query",
                             request_id, dict(query=body.vector, limit=body.top_k,
                             with_payload=True, score_threshold=float(os.getenv("MIN_SCORE", ".37"))),
                             allow_missing=True)
        hits = [] if query is None else [
            dict(id=f"S{i}", point_id=p["id"], score=p["score"], **p["payload"])
            for i, p in enumerate(query["points"], 1)]
        HITS.observe(len(hits))
        log("retrieval", request_id=request_id, count=len(hits),
            document_ids=list(dict.fromkeys(p["document_id"] for p in hits)),
            best_score=round(hits[0]["score"], 4) if hits else None)
        return dict(hits=hits, instance=INSTANCE)

    @app.get("/vector-metrics")
    async def vector_metrics():
        from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
        from fastapi import Response
        name = collection(512, 10)
        count = await db(app.state.http, "POST", f"/collections/{name}/points/count",
                         data={"exact": True}, allow_missing=True)
        VECTOR_COUNT.set(count["count"] if count else 0)
        return Response(generate_latest(VECTOR_COUNT), media_type=CONTENT_TYPE_LATEST)

if ROLE == "generation":
    @app.post("/generate")
    async def generate_route(body: Generation, request: Request):
        async with capacity(request):
            with STAGE.labels("generation").time():
                result = await generate(app.state.http, body.question, body.contexts, request.state.request_id)
        return dict(**result, instance=INSTANCE)

if ROLE == "ingestion":
    @app.post("/ingest")
    async def ingest(request: Request, filename: str, source: str = "", chunk_size: int = 512, overlap: int = 10):
        check_key(request, "INGEST_API_KEY", "x-ingest-key")
        name = Config(chunk_size=chunk_size, overlap=overlap).index()
        request_id = request.state.request_id
        if not filename.lower().endswith(".pdf") or len(filename) > 180 or "/" in filename or "\\" in filename:
            raise HTTPException(422, "A PDF filename is required")
        if source and (not source.startswith("https://") or len(source) > 500):
            raise HTTPException(422, "Use an HTTPS source link")
        byte_buffer = bytearray()
        async with capacity(request):
            try:
                async for part in request.stream():
                    if len(byte_buffer) + len(part) > MAX_PDF:
                        raise HTTPException(413, "PDF exceeds 16 MiB")
                    byte_buffer.extend(part)
                with STAGE.labels("ingestion_parse").time():
                    document, batch = await asyncio.to_thread(points, bytes(byte_buffer), filename, source, chunk_size, overlap)
            except HTTPException:
                raise
            except Exception as exc:
                log("ingestion_failed", request_id=request_id, error=type(exc).__name__)
                INDEXED.labels("documents", "invalid").inc()
                raise HTTPException(422, "Unable to extract text from PDF") from exc
            path = await ensure_collection(app.state.http, name, request_id)
            count = await db(app.state.http, "POST", path + "/points/count", request_id,
                             dict(filter=document_filter(document), exact=True))
            if count["count"] == len(batch):
                INDEXED.labels("documents", "duplicate").inc()
                log("duplicate_document", request_id=request_id, document_id=document)
                return dict(outcome="duplicate", document_id=document, chunks=len(batch))
            with STAGE.labels("ingestion_embed").time():
                for start in range(0, len(batch), 24):
                    items = batch[start:start+24]
                    vectors = await rpc(request, "indexembed", "/embed",
                                        dict(items=[p["payload"]["text"] for p in items], purpose="index"))
                    for point, vector in zip(items, vectors["vectors"], strict=True):
                        point["vector"] = vector
            with STAGE.labels("ingestion_write").time():
                await db(app.state.http, "PUT", path + "/points?wait=true", request_id, dict(points=batch))
            INDEXED.labels("documents", "indexed").inc()
            INDEXED.labels("chunks", "indexed").inc(len(batch))
            log("indexed", request_id=request_id, document_id=document, chunks=len(batch))
            return dict(outcome="indexed", document_id=document, chunks=len(batch))

if ROLE == "gateway":
    @app.post("/query")
    async def query(body: Query, request: Request):
        body.index()
        check_key(request, "QUERY_API_KEY", "x-query-key")
        started = perf_counter()
        timings, instances = {}, {"gateway": INSTANCE}
        async with capacity(request):
            try:
                async with asyncio.timeout(55):
                    async def stage(service, path, payload):
                        before = perf_counter()
                        result = await rpc(request, service, path, payload)
                        timings[service] = round(1000 * (perf_counter() - before), 3)
                        instances[service] = result.pop("instance")
                        return result
                    vector = await stage("embedding", "/embed", dict(items=[clean(body.question)], purpose="query"))
                    matches = await stage("retrieval", "/retrieve",
                                          dict(vector=vector["vectors"][0], top_k=body.top_k,
                                               chunk_size=body.chunk_size, overlap=body.overlap))
                    contexts = matches["hits"]
                    answer = await stage("generation", "/generate", dict(question=body.question, contexts=contexts)) if contexts else abstain()
            except TimeoutError as exc:
                raise HTTPException(504, "Query deadline exceeded") from exc
        OUTCOMES.labels("abstained" if answer["abstained"] else "answered", answer["mode"]).inc()
        return dict(**answer, request_id=request.state.request_id, timings_ms=timings,
                    latency_ms=round(1000 * (perf_counter()-started), 3),
                    instances=instances, contexts=contexts)
