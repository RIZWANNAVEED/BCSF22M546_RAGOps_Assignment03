"""Minimal round-robin HTTP proxy for the native-only experiment runner."""
from contextlib import asynccontextmanager
from itertools import cycle
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response

LAB = Path(os.environ["LAB_PATH"])
ORDERS = {group: cycle(range(12)) for group in ("online-embed", "online-generate", "db")}

@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(trust_env=False, timeout=85,
                                limits=httpx.Limits(max_connections=256, max_keepalive_connections=80)) as client:
        app.state.client = client
        yield

app = FastAPI(lifespan=lifespan)

@app.api_route("/{path:path}", methods=["GET","POST","PUT","PATCH","DELETE"])
async def proxy(path: str, request: Request):
    group, _, suffix = path.partition("/")
    if group in {"online-embed", "online-generate"}:
        active = (LAB / "replicas").read_text().strip()
        if group == "online-generate" and active == "live":
            ports = [8220]
        else:
            amount = 1 if active == "live" else int(active)
            base = 8111 if group == "online-embed" else 8211
            ports = list(range(base, base+amount))
        path = suffix
    else:
        ports = [6333,6343,6353]
        group = "db"
    offset = next(ORDERS[group]) % len(ports)
    for port in ports[offset:] + ports[:offset]:
        try:
            result = await app.state.client.request(
                request.method, f"http://127.0.0.1:{port}/{path}", params=request.query_params,
                headers={"x-request-id": request.headers.get("x-request-id",""),
                         "content-type": request.headers.get("content-type","application/json")},
                content=await request.body())
            return Response(result.content, status_code=result.status_code,
                            media_type=result.headers.get("content-type"))
        except httpx.ConnectError:
            continue
    return Response('{"detail":"No replica accepted connection"}', 503, media_type="application/json")
