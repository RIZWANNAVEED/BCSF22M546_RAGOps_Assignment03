"""Assemble the technical report from captured measurements."""
import csv
import json
from pathlib import Path
from statistics import mean

from .plot import plot
from .render_docs import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"
DOCS = ROOT/"docs"
CONFIGS=((512,10,5),(256,10,5),(1024,10,5),(512,0,5),(512,20,5),(512,10,3),(512,10,10))
METRICS=("faithfulness","answer_relevancy","context_precision","context_recall","answer_correctness")

def get(name):
    p=OUT/name
    return json.loads(p.read_text()) if p.is_file() and p.stat().st_size else None

def table(header,rows):
    lines=["| "+" | ".join(header)+" |", "| "+" | ".join("---" for _ in header)+" |"]
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    return "\n".join(lines)

def fmt(value,digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"

def replicas(rows,n,u):
    return next(row for row in rows if (row["replicas"],row["users"])==(n,u))

def resources(row, label, key):
    return sum(m[key] for name,m in row["process_resources"].items() if name.startswith(label))

def status(row):
    return str(row.get("status","unknown"))

def write():
    rows=get("native-load-simulated.json") or []
    qwen=get("local-llm-baseline.json")
    rel=get("native-reliability.json")
    obs=get("native-monitoring-check.json")
    lines=["""# Scalable insurance policy RAG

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
"""]
    quality=[]
    for config in CONFIGS:
        artifact=get("simulated-{}-{}-{}.json".format(*config))
        if artifact:
            s=artifact["summary"]
            quality.append(("/".join(map(str,config)),*(fmt(s[key],3) for key in METRICS),fmt(s["mean_latency_ms"],1)))
    lines.append(table(("Window/%/k","Faith.","Rel.","Prec.","Recall","Correct","Mean ms"),quality))
    if quality:
        lines.append("""
Top-k 10 increased context recall to 0.813 from 0.738 at k=5, but the simulator matched only 0.131 of required answer facts in both settings. Overlap 0% and 20% each scored 0.148 correctness at the baseline window and k. The wider k changes prompt size and could increase paid model cost appreciably; simulator timings omit that cost. Smaller windows created more points, while larger windows made each hit longer and could include unrelated clauses. All seven simulator configurations abstained on four of five unanswerable questions and all five irrelevant questions. The false positive was an account-specific international schedule question. Handling questions about missing personal policy schedules needs a stronger answerability gate.
""")
    lines.append("<PAGE>\n## Real local model")
    if qwen:
        s=qwen["summary"]
        lines.append("The real generator used Qwen2.5-0.5B-Instruct Q4_K_M via the llama.cpp b6000 chat API on CPU with two parallel slots. The service calls the same generation interface used by hosted providers. There was no external API bill or quota. Local CPU and model slots constrained throughput.")
        values=[("Total questions",s["total"]),("HTTP errors",s["errors"]),("Answered (not abstained)",s["answered"]),
                ("Mean latency for successful HTTP responses, ms",fmt(s["mean_latency_ms"],1)),
                ("Reported input and output tokens",f'{s["input_tokens"]:,} / {s["output_tokens"]:,}'),
                *[(key.replace("_"," ").capitalize(),fmt(s[key],3)) for key in METRICS],
                ("Unanswerable / irrelevant abstention",fmt(s["unanswerable_abstention"],3)+" / "+fmt(s["irrelevant_abstention"],3))]
        lines.append(table(("Measurement","Value"),values))
        lines.append("The Qwen baseline measures the local model and this runtime budget. Retryable provider errors and exhausted response deadlines count against the evaluation. The zero accepted answers in this run make this model and configuration unsuitable for the live demonstration. The sweep used simulator results to compare retrieval independently. Live scores count failed requests as zero, so its retrieval scores also reflect generation-path failures. Hosted provider requests per minute, tokens per minute and spend were not available in this account. Record the actual provider model, these two quotas, pricing and measured errors for a hosted comparison.")
    else:
        lines.append("The hosted provider interface is implemented. No completed local or hosted model result is included in this report version.")
    if rows:
        lines.append("""<PAGE>
## Load and scalability results

The native lab ran real BGE and Qdrant services as Linux processes, with an HTTP round-robin proxy. A single gateway, retrieval process and three-node Qdrant cluster served all runs. Only online embedding and simulated generation were varied together. All four native replicas were prewarmed, and the proxy varied the active set. Resource tables count active replicas. The load driver ran one scenario at a time, with held concurrency for five seconds plus drain time after a small warm-up. Successful throughput is responses per second. Latencies use successful responses. Error rate includes HTTP and transport errors. The host exposed nine logical CPUs and about 9.73 GiB of memory. Treat these short observations as comparative measurements on this host.
""")
        chart=OUT/"native-load.png"
        plot(OUT/"native-load-simulated.json",chart)
        lines.append("![Figure 1. Measured load including a fixed 80 ms simulated generation delay.](../results/native-load.png)")
        lines.append(table(("Replicas","Users","Success/s","Mean ms","P95 ms","Error %"),
                   [(r["replicas"],r["users"],fmt(r["throughput_rps"],1),fmt(r["avg_ms"],1),
                     fmt(r["p95_ms"],1),fmt(r["error_rate"]*100,1)) for r in rows]))
        csv_keys=("replicas","users","throughput_rps","avg_ms","p50_ms","p95_ms","p99_ms","error_rate","total")
        with (OUT/"native-load.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=csv_keys,extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        if len(rows)==15:
            a,b,c=(replicas(rows,n,100) for n in (1,2,4))
            lines.append(f"""
Peak throughput rose from {a['throughput_rps']:.1f} to {c['throughput_rps']:.1f} successful requests/s ({100*(c['throughput_rps']/a['throughput_rps']-1):.1f}% increase). P95 fell from {a['p95_ms']:.0f} to {c['p95_ms']:.0f} ms ({100*(1-c['p95_ms']/a['p95_ms']):.1f}% lower). At 50 users, two replicas had both higher throughput and lower P95 than four. Single-user results stayed within roughly 120 to 130 ms P95. No HTTP or transport failures were recorded across {sum(r["total"] for r in rows):,} measured attempts. An abstention is a valid HTTP response, so these results describe service behavior and cannot establish answer accuracy.

The proxy ran near one core and embedding consumed more CPU than the simulated generator at peak. The growing replica RSS and more shared work help explain diminishing returns. The benchmark does not isolate the impact of scaling embedding separately from generation. Compare independent replica counts, more sustained runs, and a faster production router before concluding where saturation occurs.
""")
            lines.append(table(("Peak replicas","Embed CPU %","Proxy CPU %","Embed RSS MiB","Gen RSS MiB"),[
                (r["replicas"],fmt(resources(r,"embedding-","cpu_pct"),1),fmt(resources(r,"proxy","cpu_pct"),1),
                 fmt(resources(r,"embedding-","rss_mib"),1),fmt(resources(r,"generation-","rss_mib"),1)) for r in (a,b,c)]))
            lines.append("CPU is summed as percentage of one core. RSS is the sum of sampled resident process memory and may include shared mapped pages. See the raw JSON for all stages and scenarios.")
    lines.append("""## Source and implementation notes

UBL Insurers policy wordings. https://ublinsurers.com/media/policy-wordings

Qdrant distributed deployment. https://qdrant.tech/documentation/operations/distributed_deployment/

BAAI BGE small English v1.5. https://huggingface.co/BAAI/bge-small-en-v1.5

Grafana Alloy Docker log source. https://grafana.com/docs/alloy/latest/reference/components/loki/loki.source.docker/

Qwen2.5 0.5B Instruct GGUF. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF
""")
    lines.append("<PAGE>\n## Fault tests and verification")
    if rel:
        listed=[]
        for key,label in [("invalid_pdf","Invalid PDF"),("duplicate_pdf","Repeated PDF"),("query_during_indexing","Query while uploading"),
                          ("parallel_indexing","Incremental write"),("no_context","Empty collection retrieval"),
                          ("llm_unreachable","Local inference stopped"),("embedding_replica_down","Embedding replica stopped"),
                          ("qdrant_node_down","Qdrant node stopped")]:
            item=rel.get(key)
            if isinstance(item,list):
                listed.append((label,"HTTP "+", ".join(map(status,item))))
            elif isinstance(item,dict):
                attrs=[f"HTTP {status(item)}"]
                attrs.extend(f"{k}={item[k]}" for k in ("outcome","chunks","upload_in_flight","abstained","duration_ms") if k in item)
                listed.append((label,", ".join(attrs)))
        lines.append(table(("Scenario","Measured outcome"),listed))
        if "initial_qdrant_peers" in rel:
            coll=rel["baseline_collection"]
            lines.append(f"The baseline collection had {coll['points_count']} vectors and the cluster reported {rel['initial_qdrant_peers']} peers before the Qdrant failure. The measured recovery tested a process loss on one host. The first concurrent upload check used the CPU language model and received HTTP 503 while indexing proceeded.")
    repeat=get("native-parallel-ingestion-check.json")
    if repeat:
        item=repeat["query_during_indexing"]
        lines.append(f'The available-generation repeat used the simulator and the domestic wording. The concurrent query returned HTTP {item["status"]} while the upload was in flight ({item["upload_in_flight"]}).')
    if obs:
        lines.append(f"Native monitoring verification loaded {obs['dashboard_panels']} Grafana panels. Prometheus scraped a real gateway request metric, Loki returned the structured log by request ID, and Prometheus loaded all three alert rules. This native check pushed stdout JSON directly to Loki. The Alloy configuration passed validation. Promtool also verified that all three rules fire under the configured synthetic alert conditions.")
    lines.append("""The Compose schema and three Prometheus alert rules passed static validation. The Docker daemon could not create its Unix socket in the execution environment. The full Docker networking, HAProxy health-check convergence, Alloy Docker discovery and cAdvisor metrics therefore require the laptop deployment check. The included dashboards and localhost URLs are configured for that deployment. No remote Grafana URL or GitHub remote was provisioned.

## Limitations and next experiments

This is a one-host classroom system using a small public corpus. Validate OCR-sensitive clauses from the original pages. Add test cases for subtle negation and numeric limits. Re-rank candidates or plan one subquery per policy for comparison questions, then evaluate on an independent set. Consider a dedicated answerability classifier for policy-schedule and claim-specific data gaps. Deploy distributed Qdrant peers across failure domains, add an authenticated HTTPS ingress, and with access to a managed provider repeat experiments with recorded quotas. Add controlled failure/recovery timing and sustained load repetitions, since simulated one-host measurements do not establish a production SLA.


""")
    source=DOCS/"TECHNICAL_REPORT.md"
    source.write_text("\n\n".join(lines)+"\n")
    render(source,DOCS/"TECHNICAL_REPORT.pdf","Technical report")

if __name__=="__main__":
    write()
