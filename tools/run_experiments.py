"""Reproduce the native lab's measured evidence after its lab-ready marker appears."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, sleep

import httpx
import psutil

from .dataset import prepare
from .evaluate import evaluate
from .load import LOADS, matrix

URL="http://127.0.0.1:8000"
OUT=Path("results")
DEFAULT={"question":"What is the maximum insured age for domestic air travel?"}

def switch(folder, value):
    tmp = folder/"replicas.next"
    tmp.write_text(str(value))
    tmp.replace(folder/"replicas")

def stop(folder, name, url):
    (folder/"kill").write_text(name)
    for _ in range(50):
        try:
            with httpx.Client(trust_env=False, timeout=.5) as client:
                client.get(url)
        except httpx.HTTPError:
            return
        sleep(.2)
    raise RuntimeError(f"{name} did not stop")

def summarize_response(response):
    result=dict(status=response.status_code)
    if response.is_success:
        body=response.json()
        result.update({k:body[k] for k in ("outcome","abstained","instances","request_id","chunks") if k in body})
    return result

def reliability(folder):
    findings={}
    switch(folder,2)
    with httpx.Client(trust_env=False, timeout=180) as client:
        def ask(**params):
            return client.post(URL+"/query",json=dict(DEFAULT,**params))
        def upload(filename, content, **params):
            return client.post("http://127.0.0.1:8001/ingest",
                               params={"filename":filename,**params},content=content)
        docs=prepare()
        doc,raw=docs[0]
        findings["invalid_pdf"]=summarize_response(upload("invalid.pdf",b"not a PDF"))
        findings["duplicate_pdf"]=summarize_response(upload(doc["filename"],raw,source=doc["url"]))
        with ThreadPoolExecutor(2) as pool:
            indexing=pool.submit(upload, doc["filename"], raw, source=doc["url"], chunk_size=256, overlap=20)
            sleep(.2)
            online=ask()
            findings["query_during_indexing"]=dict(**summarize_response(online), upload_in_flight=not indexing.done())
            findings["parallel_indexing"]=summarize_response(indexing.result())
        findings["no_context"]=summarize_response(ask(chunk_size=1024,overlap=0))
        if (folder/"llama.log").exists():
            switch(folder,"live")
            stop(folder,"llama","http://127.0.0.1:8290/health")
            begin=perf_counter()
            findings["llm_unreachable"]=dict(**summarize_response(ask()),duration_ms=round((perf_counter()-begin)*1000,1))
        switch(folder,2)
        stop(folder,"embedding-1","http://127.0.0.1:8111/readyz")
        findings["embedding_replica_down"]=[summarize_response(ask()) for _ in range(4)]
        clusters=client.get("http://127.0.0.1:6333/collections").json()["result"]["collections"]
        findings["initial_qdrant_peers"]=len(client.get("http://127.0.0.1:6333/cluster").json()["result"]["peers"])
        baseline=next(c["name"] for c in clusters if c["name"].endswith("_512_10"))
        info=client.get(f"http://127.0.0.1:6333/collections/{baseline}").json()["result"]
        findings["baseline_collection"]={k:info[k] for k in ("status","points_count")}
        findings["baseline_collection"]["settings"]=info["config"]["params"]
        stop(folder,"qdrant-3","http://127.0.0.1:6353/readyz")
        findings["qdrant_node_down"]=[summarize_response(ask()) for _ in range(4)]
        findings["prometheus_exposition"]={
            "gateway": "rag_request_seconds_bucket" in client.get(URL+"/metrics").text,
            "retrieval": "rag_retrieved_chunks_bucket" in client.get("http://127.0.0.1:8003/metrics").text,
            "qdrant": "collections_total" in client.get("http://127.0.0.1:6333/metrics").text,
        }
    (OUT/"native-reliability.json").write_text(json.dumps(findings,indent=2)+"\n")

async def load(folder):
    processes = {}
    for process in psutil.process_iter(["cmdline"]):
        try:
            env=process.environ()
            name=env.get("HOSTNAME","")
            if name.startswith(("qdrant-","embedding-","generation-")) or name in {"gateway","retrieval","proxy","ingestion","indexembed"}:
                if ("uvicorn" in " ".join(process.info["cmdline"] or []) or
                    ("qdrant" in " ".join(process.info["cmdline"] or []) and name.startswith("qdrant-"))):
                    processes[name]=process
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    async def before(count):
        switch(folder,count)
        return {name:p for name,p in processes.items()
                if not (name.startswith(("embedding-","generation-")) and
                        (not name[-1].isdigit() or int(name[-1])>count))}
    await matrix(URL,5,[1,2,4],LOADS,OUT/"native-load-simulated.json","simulated",before=before)

def main(folder):
    platform_info=dict(platform=platform.platform(),cpu_count=psutil.cpu_count(),process_cpu_affinity=len(psutil.Process().cpu_affinity()),
                       visible_memory_gib=round(psutil.virtual_memory().total/2**30,2),python=platform.python_version(),
                       backend="native Linux processes; FastAPI and 3 Qdrant nodes", 
                       llm_simulation_fixed_delay_ms=80, scenario_seconds=5)
    (OUT/"native-host.json").write_text(json.dumps(platform_info,indent=2)+"\n")
    for name in ("ingestion-baseline","ingestion-variants"):
        (OUT/f"native-{name}.json").write_bytes((folder/f"{name}.json").read_bytes())
    switch(folder,1)
    for size,overlap,k in [(512,10,5),(256,10,5),(1024,10,5),(512,0,5),(512,20,5),(512,10,3),(512,10,10)]:
        label=f"{size}-{overlap}-{k}"
        evaluate(URL,size,overlap,k,2,OUT/f"simulated-{label}.json",label)
    asyncio.run(load(folder))
    if (folder/"llama.log").exists():
        switch(folder,"live")
        evaluate(URL,512,10,5,2,OUT/"local-llm-baseline.json","Qwen2.5-0.5B-Instruct Q4_K_M via llama.cpp b6000")
    reliability(folder)

if __name__=="__main__":
    main(Path(sys.argv[1]))
