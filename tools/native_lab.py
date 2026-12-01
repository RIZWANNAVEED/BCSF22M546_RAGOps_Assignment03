"""Run the actual app and a Qdrant cluster as separate local processes.

Compose users use the other tools. This runner is useful where the Docker
daemon cannot start. It leaves raw logs and reports under --scratch.
"""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import httpx

from tools.dataset import index

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--llama")
    parser.add_argument("--gguf")
    parser.add_argument("--reuse-index", action="store_true",
                        help="Skip indexing using existing native cluster storage")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    d = args.scratch
    root_env = os.environ.copy()
    root_env.update(HF_HUB_OFFLINE="1", MODEL_CACHE=args.model_cache, TOKENIZERS_PARALLELISM="false",
                    QDRANT_URL="http://127.0.0.1:8060", OPENBLAS_NUM_THREADS="1")
    processes = {}

    def start(name, cmd, **variables):
        handle = stack.enter_context((d / f"{name}.log").open("ab"))
        proc = subprocess.Popen(cmd, stdout=handle, stderr=handle, cwd=ROOT,
                                env={**root_env, **variables, "HOSTNAME": name})
        processes[name] = proc
        return proc

    def wait_for(url, deadline=180):
        for _ in range(deadline*4):
            try:
                if client.get(url, timeout=.8).is_success:
                    return
            except httpx.HTTPError:
                pass
            sleep(.25)
        raise RuntimeError(f"Readiness timed out for {url}")

    def service(name, role, port, **variables):
        return start(name, [sys.executable, "-m", "uvicorn", "ragops.app:app", "--host", "127.0.0.1",
                            "--port", str(port), "--no-access-log"], ROLE=role, **variables)

    def peers():
        return client.get("http://127.0.0.1:6333/cluster").json()["result"]["peers"]

    with ExitStack() as stack, httpx.Client(trust_env=False) as client:
        try:
            for n in range(3):
                base = 6333 + n*10
                address = f"http://127.0.0.1:{base+2}"
                cmd = [args.qdrant, "--uri", address]
                if n:
                    cmd.extend(["--bootstrap", "http://127.0.0.1:6335"])
                start(f"qdrant-{n+1}", cmd, QDRANT__CLUSTER__ENABLED="true",
                      QDRANT__TELEMETRY_DISABLED="true", QDRANT__SERVICE__HTTP_PORT=str(base),
                      QDRANT__SERVICE__GRPC_PORT=str(base+1), QDRANT__CLUSTER__P2P__PORT=str(base+2),
                      QDRANT__STORAGE__STORAGE_PATH=str(d / f"q{n+1}"))
                wait_for(f"http://127.0.0.1:{base}/readyz")
                sleep(3 if n == 0 else 1)
            if len(peers()) != 3:
                raise RuntimeError("Three Qdrant peers did not join")
            start("proxy", [sys.executable, "-m", "uvicorn", "tools.native_proxy:app", "--port", "8060",
                            "--no-access-log"], LAB_PATH=str(d))
            service("gateway", "gateway", 8000, RETRIEVAL_URL="http://127.0.0.1:8003",
                    EMBEDDING_URL="http://127.0.0.1:8060/online-embed",
                    GENERATION_URL="http://127.0.0.1:8060/online-generate", MAX_INFLIGHT="128")
            service("retrieval", "retrieval", 8003)
            service("indexembed", "indexembed", 8005, MAX_INFLIGHT="3")
            service("ingestion", "ingestion", 8001, INDEXEMBED_URL="http://127.0.0.1:8005", MAX_INFLIGHT="2")
            service("embedding-1", "embedding", 8111, MAX_INFLIGHT="8")
            service("generation-1", "generation", 8211, GEN_MODE="simulated")
            (d / "replicas").write_text("1")
            for port in (8000, 8001, 8005):
                wait_for(f"http://127.0.0.1:{port}/readyz")
            if not args.reuse_index:
                print("Native stack ready, indexing baseline", flush=True)
                index("http://127.0.0.1:8001", [(512,10)], 2, d/"ingestion-baseline.json")
                (d / "baseline-ready").touch()
                index("http://127.0.0.1:8001", [(256,10),(512,0),(512,20),(1024,10)], 2, d/"ingestion-variants.json")
                (d / "variants-ready").touch()
                print("All collections indexed", flush=True)
            for n in range(2,5):
                service(f"embedding-{n}", "embedding", 8110+n, MAX_INFLIGHT="8")
                service(f"generation-{n}", "generation", 8210+n, GEN_MODE="simulated")
                wait_for(f"http://127.0.0.1:{8110+n}/readyz")
            if args.llama and args.gguf:
                start("llama", [args.llama,"--model",args.gguf,"--port","8290","--host","127.0.0.1",
                                "--ctx-size","8192","--parallel","2","--threads","4","--no-webui"])
                wait_for("http://127.0.0.1:8290/health", 90)
                service("generation-live", "generation", 8220, GEN_MODE="live", LLM_ALLOW_NO_KEY="1",
                        LLM_BASE_URL="http://127.0.0.1:8290/v1", LLM_MODEL="qwen2.5-0.5b-instruct", LLM_MAX_TOKENS="220")
                wait_for("http://127.0.0.1:8220/readyz")
            (d / "lab-ready").touch()
            while not (d / "stop").exists():
                control = d / "kill"
                if control.exists():
                    name = control.read_text().strip()
                    if name in processes:
                        processes[name].terminate()
                    control.unlink()
                sleep(.2)
        finally:
            for process in reversed(list(processes.values())):
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()

if __name__ == "__main__":
    main()
