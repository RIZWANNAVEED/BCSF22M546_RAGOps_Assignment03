"""Generate the report figures from captured measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(source, target):
    rows=json.loads(Path(source).read_text())
    groups=sorted({r["replicas"] for r in rows})
    fig, axes=plt.subplots(2,2,figsize=(11,7), layout="constrained")
    fig.suptitle("Insurance RAG | Simulated generation load", fontsize=18)
    colors=["#176d84","#db672b","#6b4092"]
    fields=[("throughput_rps","Successful requests / second"),("p95_ms","P95 successful latency (ms)"),
            ("error_rate","Failed requests (%)"),("avg_ms","Mean successful latency (ms)")]
    for ax,(key,title) in zip(axes.flat,fields):
        for count,color in zip(groups,colors):
            subset=[r for r in rows if r["replicas"]==count]
            values=[r[key]*100 if key=="error_rate" else r[key] for r in subset]
            ax.plot([r["users"] for r in subset],values,"o-",color=color,label=f"{count} replica(s)")
        ax.set_title(title,loc="left",fontweight="medium")
        if key=="error_rate":
            ax.set_ylim(bottom=0)
            if all(row[key]==0 for row in rows):
                ax.set_ylim(0,1)
                ax.text(.03,.78,"0% across all scenarios",transform=ax.transAxes,color="#4d5d68")
        ax.set_xlabel("Concurrent virtual users")
        ax.set_xticks(sorted({r["users"] for r in rows}))
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False)
    fig.savefig(target,dpi=165)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    a=p.parse_args()
    plot(a.input,a.output)
