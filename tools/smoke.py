"""Quick HTTP verification after the baseline corpus has been indexed."""
import argparse
import json
import os

import httpx

def smoke(base):
    with httpx.Client(trust_env=False, timeout=60, headers={"X-Query-Key":os.getenv("QUERY_API_KEY","")}) as client:
        client.get(base+"/readyz").raise_for_status()
        def ask(question, **params):
            answer=client.post(base+"/query",json=dict(question=question,**params))
            answer.raise_for_status()
            body=answer.json()
            assert answer.headers["X-Request-ID"]==body["request_id"]
            assert body["latency_ms"]>=0
            return body
        factual=ask("What maximum applies to total personal accident claims in one period of insurance?")
        assert factual["contexts"], "Corpus appears empty. Run tools.dataset."
        unsupported=ask("What is the price of Bitcoin today?",chunk_size=256,overlap=0)
        assert unsupported["abstained"] and not unsupported["citations"]
        invalid=client.post(base+"/query",json={"question":"  "})
        assert invalid.status_code==422
        return dict(mode=factual["mode"],factual_request_id=factual["request_id"],
                    retrieved=len(factual["contexts"]),citation_count=len(factual["citations"]),
                    factual_abstained=factual["abstained"],empty_collection_abstained=True,
                    invalid_request_status=invalid.status_code)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    cfg=p.parse_args()
    print(json.dumps(smoke(cfg.url.rstrip("/")),indent=2))
