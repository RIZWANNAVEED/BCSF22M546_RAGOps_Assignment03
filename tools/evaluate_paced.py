"""Automated, reference-based RAG evaluation with explicit heuristic metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import mean
from time import sleep

import httpx

ROOT = Path(__file__).resolve().parents[1]
IGNORE = set("the a an is are was were will be been should as such at to and it of in under that this by or from for with when if on but".split())

def normalize(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))

def terms(value):
    # Prefix matching accepts common inflections while preserving numbers.
    return {term[:5] for term in normalize(value).split() if term not in IGNORE}

def score(row, result):
    references = row["evidence"]
    answer = result["answer"]
    actual = result["contexts"]
    abstained = result["abstained"]
    base = dict(id=row["id"], category=row["category"], question=row["question"],
                reference_answer=row["reference_answer"], answer=answer, abstained=abstained,
                latency_ms=result["latency_ms"], timings_ms=result["timings_ms"],
                usage=result["usage"], cited_pages=[f'{c["source"]}:{c["page"]}' for c in result["citations"]],
                retrieved_pages=[f'{c["source"]}:{c["page"]}' for c in actual])
    if not references:
        return dict(**base, correct_abstention=float(abstained))
    matched, precision_sum = set(), 0.
    for rank, context in enumerate(actual, 1):
        text = normalize(context["text"])
        found = {i for i, e in enumerate(references)
                 if context["source"] == e["source"] and context["page"] == e["page"]
                 and normalize(e["anchor"]) in text}
        if found - matched:
            matched.update(found)
            precision_sum += len(matched) / rank if len(found) == 1 else min(1, len(matched)/rank)
    # Penalize redundant hits and use the fixed count of required evidence units.
    precision = min(1., precision_sum / len(references))
    points = row["required_patterns"]
    clean_answer = re.sub(r"\[S\d+\]", "", answer)
    correctness = mean(bool(re.search(pattern, clean_answer, re.I)) for pattern in points) if not abstained else 0.
    section_terms = terms(row["question"]) | terms(row["reference_answer"])
    predicted_terms = terms(clean_answer)
    overlap = len(section_terms & predicted_terms)
    relevancy = 2 * overlap / max(1, len(section_terms) + len(predicted_terms)) if not abstained else 0.
    claims = result["claims"]
    if claims:
        evidence_by_id = {context["id"]: context for context in actual}
        supports = []
        for claim in claims:
            evidence = evidence_by_id.get(claim["citation_id"], {})
            quote = claim["quote"]
            claim_terms = terms(claim["text"])
            support = terms(quote)
            valid = normalize(quote) in normalize(evidence.get("text",""))
            supports.append(len(claim_terms & support)/max(1, len(claim_terms)) if valid else 0.0)
        faithfulness = mean(supports)
    else:
        faithfulness = 0.0
    return dict(**base, faithfulness=faithfulness, answer_relevancy=relevancy,
                context_precision=precision, context_recall=len(matched)/len(references),
                answer_correctness=correctness)

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]

def evaluate(url, size, overlap, top_k, workers, output, label, limit=None, delay_seconds=0):
    if not isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("Delay must be a finite, nonnegative number")
    if delay_seconds and workers != 1:
        raise ValueError("Pacing requires one worker")
    rows = json.loads((ROOT / "data/evaluation.json").read_text())[:limit]
    with httpx.Client(trust_env=False, timeout=75, headers={"X-Query-Key":os.getenv("QUERY_API_KEY","")}) as client:
        def query(row):
            try:
                response = client.post(url.rstrip("/")+"/query",
                                       json=dict(question=row["question"], chunk_size=size, overlap=overlap, top_k=top_k))
                response.raise_for_status()
                answer = response.json()
                return dict(**score(row, answer), mode=answer["mode"])
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                return dict(id=row["id"], category=row["category"], error=type(exc).__name__,
                            status=getattr(getattr(exc,"response",None),"status_code",None))
        if delay_seconds:
            scored = []
            for count, row in enumerate(rows, 1):
                if count > 1:
                    sleep(delay_seconds)
                result = query(row)
                scored.append(result)
                status = result.get("status") or result.get("error") or "ok"
                print(f"[{count}/{len(rows)}] {row['id']} {status}", flush=True)
        else:
            with ThreadPoolExecutor(workers) as pool:
                scored = list(pool.map(query, rows))
    good = [r for r in scored if "error" not in r]
    answerable = [r for r in scored if r["category"] not in ("unanswerable","irrelevant")]
    summary = {k: mean(r.get(k,0) for r in answerable) if answerable else None for k in METRICS}
    subsets = {cat:[r for r in scored if r["category"]==cat] for cat in ("unanswerable","irrelevant")}
    summary.update({f"{cat}_abstention": mean(r.get("correct_abstention",0) for r in subset) if subset else None
                    for cat, subset in subsets.items()})
    summary.update(total=len(rows), errors=len(rows)-len(good),
                   mean_latency_ms=mean(r["latency_ms"] for r in good) if good else None,
                   input_tokens=sum(r["usage"]["input_tokens"] for r in good),
                   output_tokens=sum(r["usage"]["output_tokens"] for r in good),
                   estimated_usd=sum(r["usage"]["estimated_usd"] for r in good),
                   answered=sum(not r["abstained"] for r in good))
    result = dict(label=label, modes=sorted({r["mode"] for r in good}),
                  config=dict(chunk_size=size, overlap=overlap, top_k=top_k, workers=workers, delay_seconds=delay_seconds),
                  summary=summary, rows=scored)
    Path(output).write_text(json.dumps(result,indent=2)+"\n")
    print(label,summary,flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    parser.add_argument("--chunk-size",type=int,default=512)
    parser.add_argument("--overlap",type=int,default=10)
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--label",default="baseline")
    parser.add_argument("--output",required=True)
    parser.add_argument("--delay-seconds", type=float, default=0,
                        help="Pause after each response before starting the next question")
    args = parser.parse_args()
    if not isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be a finite, nonnegative number")
    if args.delay_seconds and args.workers != 1:
        parser.error("--delay-seconds requires --workers 1")
    evaluate(args.url, args.chunk_size, args.overlap, args.top_k, args.workers,
             args.output, args.label, delay_seconds=args.delay_seconds)
