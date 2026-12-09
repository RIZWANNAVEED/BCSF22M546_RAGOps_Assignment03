# Policy RAG | MLOps Assignment 03

An insurance-policy question-answering system backed by five UBL Insurers policy PDFs. A separate ingestion pipeline parses and embeds documents. A FastAPI query pipeline retrieves policy text from Qdrant, calls a configurable language-model API, and checks source citations. The system includes replica-aware HTTP routing, metrics, centralized logging, and reproducible evaluation.

- Begin with [the Beginner Guide](docs/BEGINNER_GUIDE.pdf).
- Read [the Technical Report](docs/TECHNICAL_REPORT.pdf) for the measured results and deployment status.
- Follow [the Demo Runbook](docs/DEMO.md) for a presentation and failure tests.
- See [architecture](docs/ARCHITECTURE.md) and [results](results/README.md).

## Run on a laptop

Install Docker Desktop on Windows/macOS or Docker Engine with Compose v2 on Linux, and install Python 3.12. Allocate roughly 8 GB of Docker memory for the full lab or more for extra embedding replicas. Start Docker Desktop first. On Windows, run these commands in PowerShell from this folder.

```powershell
Copy-Item .env.example .env
notepad .env
```

Set a strong `GRAFANA_ADMIN_PASSWORD`. For the first offline-inference demo, set `GEN_MODE=simulated`. Docker still needs internet for the first image and model download. For real generation, use `GEN_MODE=live` and set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` to a compatible provider. Configure price per million input/output tokens for cost estimates. Keep keys in the local gitignored `.env` file. After changing these values, re-create the generation container using `docker compose up -d generation`.

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-tools.txt
.venv\Scripts\python.exe -m tools.dataset
.venv\Scripts\python.exe -m tools.smoke --url http://127.0.0.1:18000
```

Allow time for downloads and cluster startup. Start ingestion once the three Qdrant containers are healthy. On macOS/Linux replace the Python setup with `python3.12 -m venv .venv` and use `.venv/bin/python`. Use `cp .env.example .env` and an editor of your choice.

The five PDFs are downloaded from their publisher and verified against SHA-256 entries in [manifest.json](data/manifest.json). Give the instructor the manifest to confirm the approved snapshot. If a source hash changes, obtain the approved PDF and place it in `data/policies/` under the manifest filename. Keep the approved files and keys out of public Git history.

## API and monitoring

| Endpoint | Purpose |
|---|---|
| `http://localhost:18000/docs` | Swagger UI for the query gateway |
| `POST http://localhost:18000/query` | Retrieve and answer a question |
| `GET http://localhost:18000/readyz` | Online pipeline readiness |
| `POST http://localhost:8001/ingest` | Admin ingestion from the deployment machine |
| `http://localhost:3000/d/policy-rag-ops/policy-rag-operations` | Grafana metrics and logs. Sign in as `admin` with your chosen password. |
| `http://localhost:3000/explore` | Loki log search through Grafana |
| `http://localhost:9090/alerts` | Prometheus rules and alert states |

In Swagger, open POST /query, click **Try it out**, replace the body, then **Execute**.

```json
{
  "question": "What maximum applies to total personal accident claims in one period of insurance?",
  "chunk_size": 512,
  "overlap": 10,
  "top_k": 5
}
```

A successful response contains `answer`, `abstained`, `citations`, `claims`, `latency_ms`, `timings_ms`, `usage`, `request_id`, `mode`, `contexts`, and `instances`. Citations identify PDF filename, page, section, URL, and chunk. Contexts expose the retrieved public passages for evaluation. A 200 abstention represents a deliberate evidence decision. A 429 means capacity is full, a 503 means a service or provider is unavailable, and a 504 is the gateway deadline. A 422 means the request or PDF is invalid.

Ingestion accepts a raw PDF as the request body, with `filename` plus optional `source`, `chunk_size`, and `overlap` query parameters. Size limit is 16 MiB and page limit is 100. Use trusted policy documents. For HTTP access control set `QUERY_API_KEY` or `INGEST_API_KEY` in `.env`. Send the corresponding `X-Query-Key` or `X-Ingest-Key` request header. CLI tools read these secrets from the calling shell environment. On Windows, you can use `$env:QUERY_API_KEY = ...` and `$env:INGEST_API_KEY = ...` in the shell that runs those tools.

### Live monitoring and logs

[Open the verified Grafana dashboard](https://eagerplateau897.grafana.net/d/policy-rag-assignment-demo/policy-rag-operations-assignment-demo?from=1796830873975&to=1796830940560&timezone=Asia%2FKarachi). Sign in with the Grafana account that received the Viewer invitation. The link opens the captured smoke-test window. In **Verified smoke test request logs**, look for request ID b3a9866d26e04234bfaca01eb0f0aed8.

## Independently scale and inspect a replica

```powershell
docker compose up -d --scale embedding=2 --scale generation=2
docker compose ps
docker compose logs --tail 20 gateway retrieval generation ingestion
```

Send several queries and compare `instances.embedding` / `instances.generation`. HAProxy resolves service IP changes through Docker DNS, load balances, and removes unhealthy endpoints. Qdrant uses three nodes and three volumes. Each collection has two shard partitions and each partition has three copies. Two replicas acknowledge writes. Ingestion uses a dedicated embedding service (`indexembed`) so OCR and bulk model calls can be scaled independently of online requests. Local volumes share one physical host in this lab.

## Reproduce quality and load experiments

The [50-question reference set](data/evaluation.json) includes paraphrased reference answers, source-page anchors, and scoring predicates. The four additional index configs may take several minutes to build due to OCR and CPU embedding.

```powershell
.venv\Scripts\python.exe -m tools.dataset --config 256:10 --config 1024:10 --config 512:0 --config 512:20
.venv\Scripts\python.exe -m tools.evaluate --url http://127.0.0.1:18000 --label baseline --output results/compose-quality.json
.venv\Scripts\python.exe -m tools.load --url http://127.0.0.1:18000 --compose --mode simulated --seconds 30 --output results/compose-load-simulated.json
.venv\Scripts\python.exe -m tools.plot results/compose-load-simulated.json results/compose-load.png
```

Use the configuration table in the report to repeat the seven-point one-factor-at-a-time sweep. Add `--chunk-size`, `--overlap`, and `--top-k` to `tools.evaluate` and set a different output path each run. Quality evaluation uses explicit heuristics, with manual evidence anchors and fact rules. It is designed for repeatable comparison. Human review is still needed for semantic accuracy.

The load tool varies embedding and generation replicas together and uses 1, 10, 25, 50 and 100 users. Configure simulated generation before running the matrix. Use the separate live quality evaluation for your provider. For a live load experiment, record the account's requests-per-minute and tokens-per-minute limits, fix a budget, set `--mode live`, and choose a quota-compatible number of users and duration. The provider account limits and prices may differ between users or tiers.

## Stopping and publishing

`docker compose stop` keeps data and dashboards for the next session. `docker compose down` removes containers while retaining named volumes. `docker compose down -v` deletes the indexed data and monitoring history.

For GitHub submission, create an empty repository in your GitHub account and copy its HTTPS URL. Choose the visibility your instructor requires. Run the following from the extracted folder, replacing `GITHUB_REPO_URL` with the URL you copied.

```powershell
git init -b main
git add .
git commit -m "Build insurance policy RAGOps assignment"
git remote add origin GITHUB_REPO_URL
git push -u origin main
```

Open the repository after pushing and confirm the examiner can access it. Use the localhost Grafana URL for a laptop demo and the hosted dashboard in [Live monitoring and logs](#live-monitoring-and-logs) for remote review.
