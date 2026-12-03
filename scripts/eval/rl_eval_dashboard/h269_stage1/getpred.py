import json
import os
import sys
import urllib.parse
import urllib.request


def get(u):
    return json.loads(urllib.request.urlopen("https://beaker.org/api/v3/" + u, timeout=120).read())


for name in sys.argv[2:]:
    e = get("experiments/kevinfarhat%2F" + name)
    j = sorted(e["jobs"], key=lambda j: j["status"].get("created", ""))[-1]
    d = j["execution"]["result"]["beaker"]
    for f in get(f"datasets/{d}/files")["page"]["data"]:
        if "predictions" in f["path"]:
            out = os.path.join(sys.argv[1], name + ".jsonl")
            urllib.request.urlretrieve(
                "https://beaker.org/api/v3/datasets/{}/files/{}".format(d, urllib.parse.quote(f["path"], safe="")), out
            )
            print(name, f["size"])
