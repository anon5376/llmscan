import json, os, sys, time, resource
from llmscan import ops
H=open(sys.argv[1]).read().split()
revs=json.load(open("/home/ubuntu/models/revs.json"))
for m in H:
    p="/home/ubuntu/models/"+m.replace("/","__"); t=time.time()
    try:
        r=ops.run("watermark.blind_func_scan",{"model":p})
        parts={e["method"].split(".")[1]:(e["verdict"],e["score"]) for e in r["parts"]}
        dt=sorted(set(json.loads(json.dumps(ops.run("inspect.summary",{"model":p})["dtypes"]))))
        print(f"{m} @{revs.get(m,'?')[:10]} {dt} -> {r['verdict']} | gauge {parts['gauge']} | inert {parts['inert']} | {time.time()-t:.1f}s",flush=True)
        if r["verdict"]=="watermark-evidence": print("    ",[f for f in r["findings"] if "watermark-evidence]" in f])
    except Exception as e: print(m,"ERROR",repr(e)[:200],flush=True)
print("peak RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
