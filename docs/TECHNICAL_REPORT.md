# Scalable insurance policy RAG

Technical report | MLOps Assignment 03 | 29 November 2026

## Objective and result

This project separates document indexing from live question answering. It retrieves policy clauses from Qdrant, generates a source-cited answer when evidence supports it, and exposes instrumentation for operating and evaluating the system. The experiment runs use the candidate public UBL Insurers policy wordings published at ublinsurers.com/media/policy-wordings. Instructor approval of the frozen snapshot remains outstanding. The snapshot manifest records each source URL and SHA-256 digest.

## Architecture and data flow

Offline pipeline. A trusted client uploads PDF bytes to independent ingestion workers. Workers parse the embedded text or run OCR where the page has little text, sanitize extraction errors, and produce page-bounded windows. The dedicated indexing embedding service converts windows into normalized 384-dimensional BGE vectors. Qdrant stores each vector and its PDF hash, name, URL, page, section label, chunk position, and text. A stable content-based point ID makes replays converge. A write requires acknowledgement from two replicas.

Online pipeline. A FastAPI gateway limits request sizes and concurrent work and generates a request identifier. Online embedding and retrieval are independent HTTP services. Qdrant uses cosine similarity to find up to top-k candidates above the configured score floor. The generation service builds a question-and-evidence prompt and sends it to an OpenAI-compatible API. An answer is published only after checking evidence IDs and exact quotes. Low evidence, invalid citations and deliberate model abstention yield an abstention. Dependencies use deadlines and bounded retries. HTTP 429 signals backpressure.

Deployment. Compose builds role-specific containers. HAProxy discovers live replicas via Docker DNS and health checks. Three Qdrant peers have named volumes, two shards per collection and three copies of each shard. The offline embedding pool is separate from the online pool. Each experiment configuration uses its own collection. Sources and monitoring endpoints are bound to loopback on the demo host. See the architecture diagram and runbook for the service map.

## Observability and operations

Prometheus scrapes throughput, request and stage latency, errors, token usage, estimated generation cost, ingestion events and retrieval statistics. cAdvisor is configured for container resource metrics. Qdrant metrics and exact baseline vector count feed Grafana. Grafana Alloy forwards structured Docker logs to Loki. Logs carry service, request ID, duration, error class and retrieved document IDs. Logs omit prompts, answers and credentials. The three rules cover high P95, errors or overload, and unavailable app targets or Qdrant quorum. The rules are visible in Prometheus. Notification delivery needs a contact point or Alertmanager setup.

<PAGE>
## Evaluation method

The 50-question rubric contains 15 factual, 10 conditional, 10 cross-document, 5 exclusions, 5 unanswerable and 5 irrelevant questions with manually composed references. The answerable questions include short evidence anchors verified on the corresponding PDF pages. Precision is rank-aware average precision over the first occurrence of reference anchors. Recall is the fraction of evidence anchors found. Relevancy is lexical F1 over answer and question/reference terms. Faithfulness is the average fraction of claim terms supported lexically by its validated quote. Correctness is the fraction of expected fact predicates matched. The latter three are repeatable heuristics, so they can over-credit repeated, negated or coincidental terms. Answerable abstentions receive zero for their answer quality metrics. The two abstention categories are scored separately.

Parameters. A one-factor-at-a-time sweep starts at 512 tokens, 10% overlap and top-k 5. Token windows are measured with a word and punctuation tokenizer. Chunks stay within a source page, so 1,024 is an upper bound. Longer chunks combine normalized BGE subwindow embeddings. The prompt carries original chunk text. Scores come from the same 50 questions at concurrency two. These questions were written from the corpus, so a second held-out question set would improve confidence.

## Quality results, simulated generation

The simulator selects source text with a lexical rule after a fixed 80 ms delay. It provides a reproducible engineering baseline and has no provider spend. These rows compare retrieval reliably against the same references. Their answer scores describe the extractive simulator.


| Window/%/k | Faith. | Rel. | Prec. | Recall | Correct | Mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512/10/5 | 0.500 | 0.136 | 0.573 | 0.738 | 0.131 | 112.0 |
| 256/10/5 | 0.575 | 0.146 | 0.450 | 0.700 | 0.140 | 109.3 |
| 1024/10/5 | 0.525 | 0.140 | 0.572 | 0.750 | 0.131 | 109.0 |
| 512/0/5 | 0.550 | 0.149 | 0.580 | 0.750 | 0.148 | 107.9 |
| 512/20/5 | 0.550 | 0.149 | 0.569 | 0.750 | 0.148 | 107.5 |
| 512/10/3 | 0.475 | 0.126 | 0.565 | 0.713 | 0.117 | 106.7 |
| 512/10/10 | 0.625 | 0.160 | 0.587 | 0.812 | 0.131 | 110.1 |


Top-k 10 increased context recall to 0.813 from 0.738 at k=5, but the simulator matched only 0.131 of required answer facts in both settings. Overlap 0% and 20% each scored 0.148 correctness at the baseline window and k. The wider k changes prompt size and could increase paid model cost appreciably; simulator timings omit that cost. Smaller windows created more points, while larger windows made each hit longer and could include unrelated clauses. All seven simulator configurations abstained on four of five unanswerable questions and all five irrelevant questions. The false positive was an account-specific international schedule question. Handling questions about missing personal policy schedules needs a stronger answerability gate.


<PAGE>
## Real local model

The real generator used Qwen2.5-0.5B-Instruct Q4_K_M via the llama.cpp b6000 chat API on CPU with two parallel slots. The service calls the same generation interface used by hosted providers. There was no external API bill or quota. Local CPU and model slots constrained throughput.

| Measurement | Value |
| --- | --- |
| Total questions | 50 |
| HTTP errors | 38 |
| Answered (not abstained) | 0 |
| Mean latency for successful HTTP responses, ms | 22248.3 |
| Reported input and output tokens | 31,065 / 237 |
| Faithfulness | 0.000 |
| Answer relevancy | 0.000 |
| Context precision | 0.142 |
| Context recall | 0.188 |
| Answer correctness | 0.000 |
| Unanswerable / irrelevant abstention | 0.000 / 0.000 |

The Qwen baseline measures the local model and this runtime budget. Retryable provider errors and exhausted response deadlines count against the evaluation. The zero accepted answers in this run make this model and configuration unsuitable for the live demonstration. The sweep used simulator results to compare retrieval independently. Live scores count failed requests as zero, so its retrieval scores also reflect generation-path failures. Hosted provider requests per minute, tokens per minute and spend were not available in this account. Record the actual provider model, these two quotas, pricing and measured errors for a hosted comparison.

<PAGE>
## Load and scalability results

The native lab ran real BGE and Qdrant services as Linux processes, with an HTTP round-robin proxy. A single gateway, retrieval process and three-node Qdrant cluster served all runs. Only online embedding and simulated generation were varied together. All four native replicas were prewarmed, and the proxy varied the active set. Resource tables count active replicas. The load driver ran one scenario at a time, with held concurrency for five seconds plus drain time after a small warm-up. Successful throughput is responses per second. Latencies use successful responses. Error rate includes HTTP and transport errors. The host exposed nine logical CPUs and about 9.73 GiB of memory. Treat these short observations as comparative measurements on this host.


![Figure 1. Measured load including a fixed 80 ms simulated generation delay.](../results/native-load.png)

| Replicas | Users | Success/s | Mean ms | P95 ms | Error % |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 9.1 | 110.0 | 118.3 | 0.0 |
| 1 | 10 | 75.1 | 131.2 | 166.9 | 0.0 |
| 1 | 25 | 136.8 | 179.8 | 238.3 | 0.0 |
| 1 | 50 | 127.5 | 383.7 | 618.7 | 0.0 |
| 1 | 100 | 82.2 | 1162.8 | 2464.2 | 0.0 |
| 2 | 1 | 9.0 | 111.4 | 117.6 | 0.0 |
| 2 | 10 | 77.5 | 126.9 | 160.8 | 0.0 |
| 2 | 25 | 144.2 | 171.4 | 227.8 | 0.0 |
| 2 | 50 | 144.6 | 340.3 | 452.2 | 0.0 |
| 2 | 100 | 96.9 | 1006.0 | 1966.8 | 0.0 |
| 4 | 1 | 8.6 | 116.9 | 130.1 | 0.0 |
| 4 | 10 | 71.3 | 138.5 | 180.6 | 0.0 |
| 4 | 25 | 129.2 | 190.9 | 258.9 | 0.0 |
| 4 | 50 | 139.1 | 349.6 | 492.3 | 0.0 |
| 4 | 100 | 102.8 | 940.7 | 1647.6 | 0.0 |


Peak throughput rose from 82.2 to 102.8 successful requests/s (25.0% increase). P95 fell from 2464 to 1648 ms (33.1% lower). At 50 users, two replicas had both higher throughput and lower P95 than four. Single-user results stayed within roughly 120 to 130 ms P95. No HTTP or transport failures were recorded across 7,108 measured attempts. An abstention is a valid HTTP response, so these results describe service behavior and cannot establish answer accuracy.

The proxy ran near one core and embedding consumed more CPU than the simulated generator at peak. The growing replica RSS and more shared work help explain diminishing returns. The benchmark does not isolate the impact of scaling embedding separately from generation. Compare independent replica counts, more sustained runs, and a faster production router before concluding where saturation occurs.


| Peak replicas | Embed CPU % | Proxy CPU % | Embed RSS MiB | Gen RSS MiB |
| --- | --- | --- | --- | --- |
| 1 | 90.4 | 95.9 | 293.6 | 60.2 |
| 2 | 104.0 | 96.4 | 586.8 | 119.9 |
| 4 | 124.8 | 88.6 | 1165.9 | 236.4 |

CPU is summed as percentage of one core. RSS is the sum of sampled resident process memory and may include shared mapped pages. See the raw JSON for all stages and scenarios.

## Source and implementation notes

UBL Insurers policy wordings. https://ublinsurers.com/media/policy-wordings

Qdrant distributed deployment. https://qdrant.tech/documentation/operations/distributed_deployment/

BAAI BGE small English v1.5. https://huggingface.co/BAAI/bge-small-en-v1.5

Grafana Alloy Docker log source. https://grafana.com/docs/alloy/latest/reference/components/loki/loki.source.docker/

Qwen2.5 0.5B Instruct GGUF. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF


<PAGE>
## Fault tests and verification

| Scenario | Measured outcome |
| --- | --- |
| Invalid PDF | HTTP 422 |
| Repeated PDF | HTTP 200, outcome=duplicate, chunks=22 |
| Query while uploading | HTTP 503, upload_in_flight=True |
| Incremental write | HTTP 200, outcome=indexed, chunks=42 |
| Empty collection retrieval | HTTP 200, abstained=True |
| Local inference stopped | HTTP 503, duration_ms=147.6 |
| Embedding replica stopped | HTTP 200, 200, 200, 200 |
| Qdrant node stopped | HTTP 200, 200, 200, 200 |

The baseline collection had 90 vectors and the cluster reported 3 peers before the Qdrant failure. The measured recovery tested a process loss on one host. The first concurrent upload check used the CPU language model and received HTTP 503 while indexing proceeded.

The available-generation repeat used the simulator and the domestic wording. The concurrent query returned HTTP 200 while the upload was in flight (True).

Native monitoring verification loaded 15 Grafana panels. Prometheus scraped a real gateway request metric, Loki returned the structured log by request ID, and Prometheus loaded all three alert rules. This native check pushed stdout JSON directly to Loki. The Alloy configuration passed validation. Promtool also verified that all three rules fire under the configured synthetic alert conditions.

The Compose schema and three Prometheus alert rules passed static validation. The Docker daemon could not create its Unix socket in the execution environment. The full Docker networking, HAProxy health-check convergence, Alloy Docker discovery and cAdvisor metrics therefore require the laptop deployment check. The included dashboards and localhost URLs are configured for that deployment. No remote Grafana URL or GitHub remote was provisioned.

## Limitations and next experiments

This is a one-host classroom system using a small public corpus. Validate OCR-sensitive clauses from the original pages. Add test cases for subtle negation and numeric limits. Re-rank candidates or plan one subquery per policy for comparison questions, then evaluate on an independent set. Consider a dedicated answerability classifier for policy-schedule and claim-specific data gaps. Deploy distributed Qdrant peers across failure domains, add an authenticated HTTPS ingress, and with access to a managed provider repeat experiments with recorded quotas. Add controlled failure/recovery timing and sustained load repetitions, since simulated one-host measurements do not establish a production SLA.



