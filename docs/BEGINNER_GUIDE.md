# RAG from zero

Machine Learning Operations | A beginner's guide to the insurance policy project

## 1. Why are we building this?

Imagine a customer asks a call-centre agent whether a policy covers flood damage. A careful agent opens the right policy booklet, finds the loss and damage clause, checks the exceptions, and gives the customer the page number. Our system follows that workflow with software.

**RAG means Retrieval-Augmented Generation.** Retrieval finds passages relevant to a question. Augmented means those passages are included as evidence for the model. Generation turns that evidence into an answer. A citation tells the reader where to verify it. An abstention means the system says it lacks enough information. If a user asks for a personal claim status, the documents cannot supply the missing record.

**MLOps** is the work of running a machine-learning application reliably. **RAGOps** applies that work to document ingestion, search and answer generation. Think of the assignment as a call centre that needs enough staff for busy hours, a record of failures, and a quality team checking customer answers.

## 2. Follow one PDF through ingestion

The offline pipeline turns a folder of PDFs into a searchable collection. In this project “offline” means independent of a customer's live request. The ingestion worker can run while the online service is answering questions.

1. **Parse the PDF.** Read each page. A normal PDF may already contain selectable text. A scanned one is like a photo of a page. OCR, or optical character recognition, reads letters from that image.
2. **Clean and chunk.** Spaces and invalid text characters are normalized. A chunk is a span of tokens from one page. A token here is a word or punctuation mark according to the project's tokenizer. A 512-token window with 10% overlap repeats roughly 51 tokens at a boundary. That can keep a condition that straddles two windows searchable.
3. **Embed each chunk.** BGE is a small open-source model that represents a passage with 384 numbers. These numbers are a vector. People may ask about a “car” even if the wording says “motor car”. Similar meanings can give similar vectors. The model compresses some details, so the stored original text is still essential.
4. **Write to Qdrant.** Qdrant stores each vector next to its source, page and text. The PDF's SHA-256 digest is a fingerprint of its bytes. The same digest, page and chunk number produce the same point ID. Uploading the same bytes twice therefore keeps one copy of each point.

Try it with a physical book. Write its title and page number on three index cards, then summarize each page. Find the best card for a question without opening every page. The cards play the role of chunks and Qdrant is the searchable card catalogue.

<PAGE>

## 3. Follow one question through the API

A REST API lets one program send an HTTP request to another program. JSON is the structured text format used for that request. FastAPI provides the endpoints and an interactive browser page called Swagger.

1. A user sends a POST request to /query. The gateway assigns a request ID.
2. The online embedding service turns the question into a vector using the same BGE model as ingestion. Think of the model as a coordinate system. If the passages and questions use different coordinate systems, a nearby point has little meaning.
3. The retrieval service asks Qdrant for the closest chunks. **Top-k** is the most chunks retrieval may return. With top-k 5, the generator could receive up to five candidates. The threshold can remove low-similarity candidates.
4. The generation service sends the question and passages to a language-model API. A **prompt** is the input the service constructs for that model.
5. The service accepts claims with a source ID and a quote present in that source. The API returns the text, source page and processing times. A quote's presence helps verify the trail. Read the source to check whether it actually supports the full claim.

**Worked example.** Ask “What maximum applies to total personal accident claims in one period of insurance?” The measured simulator returned the rule that the combined payout is capped at the sum insured. It cited page 1 of the personal accident wording. Open that page and check the cap yourself. Then ask the corresponding question for a personal policy schedule that you have never uploaded. The exact payout amount cannot be established from the wording alone.

## 4. Serve more users and survive a failure

A **container** packages a service with the files and dependencies it needs. **Docker Compose** starts the related containers and connects them on one network. It also creates persistent volumes that keep indexed data across normal restarts.

A **replica** is another running copy of a service. A **load balancer** distributes requests among healthy copies. At a supermarket, opening another checkout can help when checkout is the bottleneck. It will help less if people are waiting at the same shared weighing station. In this project, adding generation replicas can help when generation is congested. Qdrant, the gateway, a shared CPU or a provider rate limit can become the next constraint.

**Sharding** splits the index into parts. Two shards are like two drawers of cards. **Replication** keeps copies of each drawer on other peers. This project uses two shards with three copies each. The three nodes share one computer in the lab, so a single node can fail while a whole-host failure still takes the lab offline.

A **health check** tests whether a service can receive traffic. A **timeout** limits how long one call can wait. A **bounded retry** gives a temporary failure a limited number of extra tries. **Backpressure** protects a busy service by making clients slow down, for example by responding with HTTP 429.

<PAGE>

## 5. Read the dashboard like an operator

**Prometheus** collects numbers over time. **Grafana** displays the numbers as charts. **Grafana Alloy** collects container log lines and **Loki** stores them so they can be searched together. A request ID works like a parcel tracking number across the gateway, retrieval and generation logs.

| Term | What it tells you |
|---|---|
| Throughput | How many successful questions the system handles per second |
| Latency | How long one question takes |
| P95 latency | Roughly 95 out of 100 observed successful requests finish within this time |
| Error rate | What fraction of measured attempts fail |
| Stage latency | Which step took the time |
| CPU and memory | How busy the services are and how much RAM they occupy |
| Tokens and cost | How much model input and output were processed and the estimated bill |

Imagine a restaurant where average wait time looks acceptable. If most meals take two minutes but five orders take 20, the average hides the slow tail. P95 and P99 help you see the long waits. Alert rules can raise a signal for high P95, high error rate and a missing core service.

## 6. Score answers and measure performance

A **reference answer** is a human-written answer verified against cited source pages. The test set has 15 factual, 10 conditional, 10 cross-document, 5 exclusion, 5 unanswerable and 5 irrelevant questions.

| Metric | Example check |
|---|---|
| Answer relevancy | Did the answer address the domestic trip question? |
| Faithfulness | Does the answer stay within its cited evidence? |
| Context precision | Was the actual clause near the top of the retrieved results? |
| Context recall | Were all required source clauses retrieved for a comparison? |
| Answer correctness | Did the answer cover expected facts such as the seven-day domestic ceiling? |
| Correct abstention | Did the system say it lacked information for a missing claim file or an unrelated Bitcoin question? |

The automated scores use lexical and evidence-anchor rules. A claim can share words with its source and still reverse its meaning. Review wrong answers and ambiguous answers manually. The technical report explains how these rules were applied.

A load test sends many requests at the same time. Compare the same mix of questions at 1, 2 and 4 replicas. More users can increase throughput until a bottleneck fills up. A simulated model adds a fixed wait and provides an infrastructure baseline. A real model has changing response lengths and execution times, so its measurements belong in a separate table.

<PAGE>

## 7. Practise and explain it aloud

1. Which service should scale if OCR is slow but queries are fast? **Answer.** Scale ingestion or index embeddings based on the slow stage. Leave query capacity alone.
2. Why can top-k 10 hurt a system? **Answer.** It may recover more evidence but can add irrelevant passages, prompt tokens, processing time and cost.
3. Why is “I lack enough information” a good result for a specific claim status? **Answer.** Policy wording describes rules. It does not contain the customer's claim record.
4. How would you find a slow query's cause? **Answer.** Look at stage timings, find the request ID in Loki, and inspect resource and error charts for that interval.
5. How do you demonstrate fault tolerance? **Answer.** Stop one replica, send the same request, and show that another replica handled it. Measure the interruption and report the actual result.

**Suggested demo opening.** “This project makes insurance PDFs searchable and uses the most relevant passages to answer with page citations. I can add documents while queries stay available. I measured what happens as traffic rises and tested failures in the query path.”

**First laptop session.** Extract the project, open README.md, start Docker Desktop, then follow the simulated setup. Ask the personal-accident question from the worked example, read the cited page, and find that query in Grafana. Once you can explain those three steps, run the live-provider demo and compare its output.

**Where to find it in the code.** Start with ragops/app.py for the REST endpoints and stage calls. Then read ragops/index.py for PDF parsing and Qdrant, ragops/generate.py for the prompt and citation checks, compose.yaml for the deployment, and tools/evaluate.py for scoring. Open results/README.md to find the collected measurements.
