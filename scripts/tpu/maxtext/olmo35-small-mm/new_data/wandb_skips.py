#!/usr/bin/env python3
"""wandb_skips.py RUN [RUN ...]: over every logged update (read in ranges of 4,000 so that none is sampled away), the number of
rows, of missing steps, of rows with optim/step_skipped != 0, and the loss range. W&B project ai2-llm/olmo35-maxtext; key from
~/.netrc, never printed."""
import json, subprocess, sys
def part(run, lo, hi):
    spec = json.dumps({"keys": ["_step", "optim/step_skipped", "learning/loss"], "samples": 5000, "minStep": lo, "maxStep": hi})
    q = {"query": 'query($s: [JSONString!]!) { project(name:"olmo35-maxtext", entityName:"ai2-llm") { run(name:"%s") { sampledHistory(specs: $s) } } }' % run,
         "variables": {"s": [spec]}}
    out = subprocess.run(["curl", "-s", "--netrc", "-A", "run-status-check", "-H", "Content-Type: application/json", "-d", json.dumps(q),
                          "https://api.wandb.ai/graphql"], capture_output=True, text=True, timeout=180).stdout
    return json.loads(out)["data"]["project"]["run"]["sampledHistory"][0]
for run in sys.argv[1:]:
    rows = {}
    try:
        for lo in range(0, 12000, 4000):
            for r in part(run, lo, lo + 4000):
                rows[r["_step"]] = r
    except Exception as e:
        print(run, "no history:", repr(e)[:200]); continue
    steps = sorted(rows)
    missing = sorted(set(range(steps[0], steps[-1] + 1)) - set(steps))
    sk = [s for s in steps if rows[s].get("optim/step_skipped")]
    nokey = [s for s in steps if "optim/step_skipped" not in rows[s]]
    losses = [rows[s]["learning/loss"] for s in steps if isinstance(rows[s].get("learning/loss"), (int, float))]
    print(run, "rows", len(steps), "steps", steps[0], "..", steps[-1], "missing", len(missing), missing[:5], "rows without the counter", len(nokey),
          "skipped!=0:", len(sk), sk[:10], "loss min/max %.3f/%.3f" % (min(losses), max(losses)), "last-100 mean %.3f" % (sum(losses[-100:]) / 100))
