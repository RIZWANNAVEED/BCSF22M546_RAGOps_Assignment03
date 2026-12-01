"""Closed-loop concurrent HTTP load generator and resource sampler."""
import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [r["question"] for r in json.loads((ROOT/"data/evaluation.json").read_text())
           if r["category"] in ("factual", "complex")]
LOADS=(1,10,25,50,100)

def percentile(values, q):
    return sorted(values)[max(0, math.ceil(len(values)*q)-1)] if values else None

async def benchmark(url, users, seconds, replicas, processes=None, compose=False, expected=None):
    stats, successful = Counter(), []
    seen = set()
    resources = []
    limits=httpx.Limits(max_connections=200,max_keepalive_connections=115)
    async with httpx.AsyncClient(limits=limits, timeout=60, trust_env=False,
                                headers={"X-Query-Key":os.getenv("QUERY_API_KEY","")}) as client:
        await asyncio.gather(*(client.post(url+"/query",json={"question":QUERIES[i]}) for i in range(min(users,4))))
        deadline=perf_counter()+seconds
        async def sample():
            while perf_counter()<deadline:
                if processes:
                    readings={name:{"cpu_pct":p.cpu_percent(),"rss_mib":p.memory_info().rss/1048576}
                              for name,p in processes.items() if p.is_running()}
                elif compose:
                    proc = await asyncio.create_subprocess_exec("docker","stats","--no-stream","--format","{{json .}}",
                                                               stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL)
                    stdout,_ = await proc.communicate()
                    readings={}
                    for line in stdout.splitlines():
                        item=json.loads(line)
                        if not item["Name"].startswith("policy-rag-"):
                            continue
                        value, _ = item["MemUsage"].split("/",1)
                        for suffix,factor in (("GiB",1024),("MiB",1),("KiB",1/1024),("B",1/1048576)):
                            if value.strip().endswith(suffix):
                                rss=float(value.strip()[:-len(suffix)])*factor
                                break
                        else:
                            continue
                        readings[item["Name"]]=dict(cpu_pct=float(item["CPUPerc"].strip("%")),rss_mib=rss)
                else:
                    readings={}
                if readings:
                    resources.append(readings)
                await asyncio.sleep(1)
        async def user(index):
            n=index
            while perf_counter()<deadline:
                started=perf_counter()
                try:
                    r=await client.post(url+"/query",json={"question":QUERIES[n%len(QUERIES)]})
                    stats[str(r.status_code)]+=1
                    if r.is_success:
                        response=r.json()
                        if expected and response["mode"]!=expected:
                            raise ValueError(f"Expected {expected}, received {response['mode']}")
                        successful.append((perf_counter()-started)*1000)
                        seen.update(response["instances"].items())
                except httpx.RequestError:
                    stats["transport_error"]+=1
                n+=1
        start=perf_counter()
        task=asyncio.create_task(sample())
        try:
            await asyncio.gather(*(user(n) for n in range(users)))
        finally:
            await task
        elapsed=perf_counter()-start
    counts=sum(stats.values())
    if processes and len(resources)>1:
        resources=resources[1:]
    names=sorted({name for s in resources for name in s})
    per_process={name:{key:mean(s[name][key] for s in resources if name in s)
                       for key in ("cpu_pct","rss_mib")} for name in names}
    return dict(mode=expected,replicas=replicas,users=users,wall_s=elapsed,total=counts,
                throughput_rps=len(successful)/elapsed,offered_completed_rps=counts/elapsed,
                avg_ms=mean(successful) if successful else None,p50_ms=percentile(successful,.5),
                p95_ms=percentile(successful,.95),p99_ms=percentile(successful,.99),
                error_rate=(counts-len(successful))/max(1,counts),statuses=dict(stats),
                observed_instances={role:sorted(i for r,i in seen if r==role) for role,_ in seen},
                process_resources=per_process)

async def matrix(url, seconds, replica_counts, workloads, output, expected, compose=False, before=None):
    rows=[]
    for count in replica_counts:
        processes=await before(count) if before else None
        if compose:
            proc=await asyncio.create_subprocess_exec("docker","compose","up","-d","--no-build","--wait",
                                                     "--scale",f"embedding={count}","--scale",f"generation={count}",
                                                     "embedding","generation")
            if await proc.wait():
                raise RuntimeError("Compose scaling failed")
            await asyncio.sleep(6)
        for users in workloads:
            row=await benchmark(url,users,seconds,count,processes,compose,expected)
            rows.append(row)
            Path(output).write_text(json.dumps(rows,indent=2)+"\n")
            print({k:row[k] for k in ("replicas","users","throughput_rps","p95_ms","error_rate")},flush=True)
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--seconds",type=int,default=15)
    p.add_argument("--replicas",nargs="+",type=int,default=[1,2,4])
    p.add_argument("--users",nargs="+",type=int,default=LOADS)
    p.add_argument("--mode",choices=["simulated","live"],required=True)
    p.add_argument("--compose",action="store_true")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if not a.compose and len(a.replicas)>1:
        p.error("Use --compose to scale automatically or pass the currently deployed replica count")
    asyncio.run(matrix(a.url,a.seconds,a.replicas,a.users,a.output,a.mode,a.compose))
