import json
import sys
import urllib.request


def get(u):
    return json.loads(urllib.request.urlopen("https://beaker.org/api/v3/" + u, timeout=120).read())


out = {}
for i in open(sys.argv[1]).read().split():
    e = get("experiments/" + i)
    j = sorted(e.get("jobs", []), key=lambda j: j["status"].get("created", ""))[-1]
    s = j["status"]
    rec = {"id": i, "exit": s.get("exitCode"), "done": "exited" in s or "finalized" in s, "attempts": len(e["jobs"])}
    if rec["done"] and rec["exit"] == 0:
        try:
            m = get("datasets/{}/files/metrics.json".format(j["execution"]["result"]["beaker"]))
            rec["tasks"] = [
                {
                    "task": t["task"],
                    "n": t["num_instances"],
                    "primary": t.get("primary_metric"),
                    "metrics": t["metrics"],
                    "gen": t.get("generation_counts"),
                }
                for t in m["tasks"]
            ]
        except Exception as x:
            rec["error"] = str(x)
    out[e["name"]] = rec
json.dump(out, open(sys.argv[2], "w"), indent=1)
for n, r in out.items():
    line = [n.replace("peer-rl-", ""), "done" if r["done"] else "running", "exit={}".format(r["exit"])]
    for t in r.get("tasks", []):
        line.append(
            json.dumps({k: {a: round(100 * b, 1) for a, b in v.items()} for k, v in t["metrics"].items()})[:230]
        )
        line.append(str(t["gen"]))
    print(" | ".join(line))
