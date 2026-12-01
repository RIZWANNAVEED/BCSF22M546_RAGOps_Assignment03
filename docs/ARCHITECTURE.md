# Architecture

```mermaid
flowchart TB
    P["Policy PDFs and SHA-256 manifest"] --> I["Ingestion replicas"]
    I --> X["Offline embedding replicas"]
    I --> Q[("Qdrant cluster: 2 shards, 3 copies")]
    X --> I
    U["REST client"] --> H["HAProxy"]
    H --> G["Gateway replicas"]
    G --> E["Online embedding replicas"]
    G --> R["Retrieval replicas"]
    R --> Q
    G --> L["Generation replicas"]
    L --> A["Language model API"]
    G --> U
```

```mermaid
flowchart TB
    S["Application replicas and Qdrant"] -->|Metrics| P["Prometheus / alerts"]
    C["Container CPU and memory"] -->|cAdvisor| P
    S -->|JSON stdout| A["Grafana Alloy"]
    A --> L[("Loki")]
    P --> G["Grafana"]
    L --> G
```

Online calls travel through the same internal HAProxy instance in Compose. The diagram emphasizes ownership of each processing stage. Each application role builds from a shared FastAPI package with independently configurable entry points. Index workers and query embedders load the same model weights and apply the same sanitization, while using the model's document/query encode entry points.

Collections are separated by model fingerprint, chunk size, and overlap. Per-page chunks carry deterministic point IDs keyed by PDF content hash, page, and chunk position. Repeated writes converge to one set of points even if workers race. A duplicate can still re-parse and concurrent workers can do redundant compute. A new PDF version is a new content hash. Retiring older versions requires a publication and retention policy before handling a mutable production corpus.

The gateway returns only claims with a valid source ID and a quote that occurs verbatim after normalization. Semantic entailment remains a model/evaluation concern. Documents and questions are treated as data in the prompt, and all app logs avoid request bodies, provider keys, question text, generated answers, and document contents. Access to the Docker socket is powerful. Keep this monitoring stack within a trusted, local deployment boundary.
