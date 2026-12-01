"""Download, verify and upload the frozen public-source corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

import httpx

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifest.json"

def prepare():
    docs = json.loads(MANIFEST.read_text())["documents"]
    def load(doc):
        path = ROOT / "data/policies" / doc["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            content = path.read_bytes()
        else:
            with urlopen(Request(doc["url"], headers={"User-Agent": "Policy-RAG-course-project/1.0"}), timeout=60) as response:
                content = response.read(16 * 1024 * 1024 + 1)
        if sha256(content).hexdigest() != doc["sha256"]:
            raise ValueError(f"Snapshot hash mismatch for {path.name}. Obtain the approved copy.")
        if not path.exists():
            path.write_bytes(content)
        return doc, content
    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(load, docs))

def index(base, configs, workers, output=None):
    docs = prepare()
    files = [(doc, raw, size, overlap) for size, overlap in configs for doc, raw in docs]
    with httpx.Client(timeout=220, trust_env=False) as client:
        def upload(item):
            doc, raw, size, overlap = item
            for attempt in range(4):
                result = client.post(base.rstrip("/") + "/ingest", content=raw,
                                     headers={"X-Ingest-Key": os.getenv("INGEST_API_KEY",""),
                                              "Content-Type": "application/pdf"},
                                     params=dict(filename=doc["filename"], source=doc["url"],
                                                 chunk_size=size, overlap=overlap))
                if result.status_code not in (429, 503, 504) or attempt == 3:
                    break
                sleep(.4 * (2 ** attempt))
            result.raise_for_status()
            row = dict(filename=doc["filename"], chunk_size=size, overlap=overlap, **result.json())
            print(json.dumps(row), flush=True)
            return row
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(upload, files))
    if output:
        Path(output).write_text(json.dumps(rows, indent=2)+"\n")
    return rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--config", action="append", help="Window size:overlap. Default 512:10")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.download_only:
        for doc, raw in prepare():
            print(doc["filename"], len(raw), doc["sha256"])
    else:
        configurations = [tuple(map(int, text.split(":"))) for text in (args.config or ["512:10"])]
        index(args.url, configurations, args.workers, args.output)
