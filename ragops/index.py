"""PDF extraction, token windows and deterministic Qdrant indexing."""
import asyncio
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
import re
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from fastapi import HTTPException
from pypdf import PdfReader

from .common import outbound

MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QDRANT = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
SIZE = int(os.getenv("VECTOR_SIZE", "384"))
SHARDS = int(os.getenv("QDRANT_SHARDS", "2"))
REPLICA = int(os.getenv("QDRANT_REPLICATION", "3"))
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def collection(n, overlap):
    model = sha256(MODEL.encode()).hexdigest()[:10]
    return f"policies_{model}_{n}_{overlap}"

def clean(text):
    return re.sub(r"\s+", " ", text.encode("utf-8", "replace").decode("utf-8").replace("\x00", " ").replace("\u00ad", "")).strip()

def parse(raw):
    if not raw.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")
    with TemporaryDirectory() as scratch:
        file = Path(scratch) / "input.pdf"
        file.write_bytes(raw)
        reader = PdfReader(BytesIO(raw), strict=False)
        if reader.is_encrypted or not 0 < len(reader.pages) <= 100:
            raise ValueError("Unsupported encrypted or oversized document")
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if len(clean(text)) < 45:
                prefix = str(Path(scratch) / "page")
                subprocess.run(["pdftoppm", "-f", str(number), "-l", str(number), "-r", "220",
                                "-gray", "-singlefile", "-png", str(file), prefix],
                               check=True, capture_output=True, timeout=22)
                text = subprocess.run(["tesseract", f"{prefix}.png", "stdout", "-l", "eng"],
                                      check=True, capture_output=True, text=True, timeout=25).stdout
            text = text.strip()
            if text:
                yield number, text

def chunks(page_text, size, overlap):
    """Token spans preserve source punctuation."""
    step = max(1, size - size * overlap // 100)
    text = clean(page_text)
    tokens = list(TOKEN.finditer(text))
    for start in range(0, len(tokens), step):
        end = min(start + size, len(tokens))
        yield text[tokens[start].start():tokens[end - 1].end()]
        if end == len(tokens):
            break

def section_label(page_text, number):
    # PDFs do not consistently expose heading metadata. Take the first short title.
    for line in page_text.splitlines()[:14]:
        line = clean(line)
        if re.search(r"[A-Za-z]", line) and 4 <= len(line) <= 90:
            return line
    return f"Page {number}"

@lru_cache(maxsize=6)
def parsed_pages(raw):
    return tuple(parse(raw))

def points(raw, filename, source, chunk_size, overlap):
    document = sha256(raw).hexdigest()
    result = []
    for page, text in parsed_pages(raw):
        section = section_label(text, page)
        for number, chunk in enumerate(chunks(text, chunk_size, overlap)):
            point_id = str(uuid5(NAMESPACE_URL, f"{document}:{page}:{number}"))
            payload = dict(document_id=document, source=filename, url=source,
                           page=page, section=section, chunk=number, text=chunk)
            result.append(dict(id=point_id, payload=payload))
    if not result or len(result) > 2000:
        raise ValueError("Document contains no usable text or too many chunks")
    return document, result

async def db(client, method, path, request_id="", data=None, allow_missing=False):
    kwargs = {"json": data} if data is not None else {}
    response = await outbound(client, method, QDRANT + path, dependency="qdrant",
                              request_id=request_id, **kwargs)
    if allow_missing and response.status_code == 404:
        return None
    if response.is_error:
        raise HTTPException(503, "Vector database rejected operation")
    return response.json()["result"]

async def ensure_collection(client, name, request_id):
    path = f"/collections/{name}"
    for attempt in range(4):
        info = await db(client, "GET", path, request_id, allow_missing=True)
        if info is not None:
            config = info["config"]["params"]
            if (config["vectors"]["size"], config["shard_number"], config["replication_factor"]) != (SIZE, SHARDS, REPLICA):
                raise HTTPException(503, "Existing vector collection configuration differs")
            return path
        try:
            await db(client, "PUT", path, request_id, {
                "vectors": {"size": SIZE, "distance": "Cosine"},
                "shard_number": SHARDS, "replication_factor": REPLICA,
                "write_consistency_factor": min(REPLICA, 2),
            })
        except HTTPException:
            # Another worker may create this collection concurrently.
            pass
        await asyncio.sleep(.25 * (attempt + 1))
    raise HTTPException(503, "Vector collection initialization is still pending")

def document_filter(document):
    return {"must": [{"key": "document_id", "match": {"value": document}}]}
