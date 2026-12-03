import json
import sys
import urllib.request


def get(u):
    return json.load(urllib.request.urlopen("https://beaker.org/api/v3/" + u, timeout=60))


for i in sys.argv[1:]:
    e = get("experiments/" + i)
    jobs = sorted(e.get("jobs", []), key=lambda j: j["status"].get("created", ""))
    if not jobs:
        print(e["name"], "nojobs")
        continue
    j = jobs[-1]
    s = j["status"]
    state = (
        "done"
        if "exited" in s or "finalized" in s
        else "running"
        if "started" in s
        else "scheduled"
        if "scheduled" in s
        else "queued"
    )
    print(
        e["name"],
        j["id"],
        state,
        "exit={}".format(s.get("exitCode")),
        "attempts=%d" % len(jobs),
        (e.get("description") or "")[:70],
        s.get("message", "")[:80],
    )
