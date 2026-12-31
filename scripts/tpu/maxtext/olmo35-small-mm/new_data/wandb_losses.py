#!/usr/bin/env python3
"""Print the logged loss of the first N updates (default 21) of TPU runs from W&B, one line per run.

  python3 -I wandb_losses.py RUN_NAME [RUN_NAME ...] [--n 21] [--key loss]

Project ai2-llm/olmo35-maxtext; the key comes from ~/.netrc (curl --netrc) and is never printed. At update 0 the
learning rate is still near zero, so two runs from the same checkpoint that print the same first losses were fed the
same first batches, whatever their learning rate or slice.
"""
import json, subprocess, sys

a = sys.argv[1:]
n = int(a[a.index("--n") + 1]) if "--n" in a else 21
key = a[a.index("--key") + 1] if "--key" in a else "learning/loss"
runs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--n", "--key"))]
for run in runs:
    q = {"query": 'query { project(name:"olmo35-maxtext", entityName:"ai2-llm") { run(name:"%s") { history(minStep: 0, maxStep: %d, samples: %d) } } }' % (run, n, n)}
    out = subprocess.run(["curl", "-s", "--netrc", "-A", "run-status-check", "-H", "Content-Type: application/json", "-d", json.dumps(q),
                          "https://api.wandb.ai/graphql"], capture_output=True, text=True, timeout=90).stdout
    try:
        rows = [json.loads(r) for r in json.loads(out)["data"]["project"]["run"]["history"]]
    except Exception:
        print(run, "no history:", out[:200]); continue
    ks = sorted(k for k in rows[0] if key in k.lower())[:8] if rows else []
    k = key if rows and key in rows[0] else (ks[0] if ks else key)
    print(run, "[%s]" % k, " ".join("%s:%.3f" % (r.get("_step"), r[k]) for r in rows if k in r))
    if rows and k != key: print("  keys with %r: %s" % (key, ks))
