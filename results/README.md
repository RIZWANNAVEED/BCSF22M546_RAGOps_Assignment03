# Evidence and reproduction

The files prefixed `native-` were measured on a Linux process deployment, using FastAPI, BGE and a real three-node Qdrant cluster. The process benchmark used a round-robin HTTP proxy. The replica matrix varied online embedding and generation together, with a single gateway and retrieval service.

- `native-host.json` describes the machine, time window and simulator setting.
- `native-ingestion-*.json` records indexed or duplicate documents by corpus and chunk configuration. The lab resumed on persistent Qdrant directories after earlier indexing attempts, so already present documents can appear as duplicates.
- `simulated-*.json` contains seven configurations and 50 per-question rows each. The extractive simulator uses a fixed 80 ms delay and makes no external LLM calls. Treat its correctness and abstention as simulator scores.
- `native-load-simulated.json` contains request and CPU/RSS metrics for 15 scenarios. Throughput and latency describe successful responses. Error rate includes all HTTP and transport failures. CPU is percent of one logical CPU per process, so multithreaded processes can exceed 100%. RSS includes resident mapped pages, so summed RSS is an upper proxy, especially across model replicas.
- `native-load.png` and `native-load.csv` are human-readable views of the raw results.
- `local-llm-baseline.json`, when present, contains the separate real local Qwen measurement. Token counts are from the compatible inference API.
- `native-reliability.json` and `native-monitoring-check.json`, when present, contain the measured failure cases and monitoring validation.

Packaged quality results preserve per-question metrics and source references. Generated answer strings can be inspected by rerunning the evaluator against the original PDFs. The deployment files were validated separately. Rerun the Compose matrix on the target host to compare Docker networking, cAdvisor and HAProxy with the native lab. Use at least 30 seconds per scenario and multiple repetitions for an assessed capacity estimate.
