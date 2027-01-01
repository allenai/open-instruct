#!/usr/bin/env python3
"""wandb_batches.py RUN_A RUN_B [--upto N]: are two TPU runs fed the same batches?

Compares, update by update, three logged quantities that depend on the batch alone and not on the model's weights:
learning/tokens_text, learning/tokens_img and learning/total_weights. Two runs with the same data order (a seed run and
its sibling on another recipe or slice) agree on all three at every update; a bundle run and its control agree on
tokens_text (the text rows are the same) and differ on the image side. Losses cannot show this as sharply: they differ
in the third decimal across slices even at update 0. Reads every update in ranges of 4,000 (W&B samples longer ranges).
Project ai2-llm/olmo35-maxtext; key from ~/.netrc, never printed.
"""
import json, subprocess, sys

KEYS = ["learning/tokens_text", "learning/tokens_img", "learning/total_weights"]


def history(run, upto):
    rows = {}
    for lo in range(0, upto + 1, 4000):
        spec = json.dumps({"keys": ["_step"] + KEYS, "samples": 5000, "minStep": lo, "maxStep": min(lo + 4000, upto + 1)})
        q = {"query": 'query($s: [JSONString!]!) { project(name:"olmo35-maxtext", entityName:"ai2-llm") { run(name:"%s") { sampledHistory(specs: $s) } } }' % run,
             "variables": {"s": [spec]}}
        out = subprocess.run(["curl", "-s", "--netrc", "-A", "run-status-check", "-H", "Content-Type: application/json", "-d", json.dumps(q),
                              "https://api.wandb.ai/graphql"], capture_output=True, text=True, timeout=180).stdout
        for r in json.loads(out)["data"]["project"]["run"]["sampledHistory"][0]:
            rows[r["_step"]] = r
    return rows


a = sys.argv[1:]
upto = int(a[a.index("--upto") + 1]) if "--upto" in a else 11087
runs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--upto")]
A, B = (history(r, upto) for r in runs[:2])
common = sorted(set(A) & set(B))
print("%s vs %s: %d and %d logged updates, %d in common (0..%d)" % (runs[0], runs[1], len(A), len(B), len(common), common[-1] if common else -1))
for k in KEYS:
    same = [s for s in common if k in A[s] and k in B[s] and abs(A[s][k] - B[s][k]) <= 1e-6 * max(1.0, abs(A[s][k]))]
    diff = [s for s in common if s not in set(same)]
    print("  %-24s equal at %d of %d updates%s" % (k, len(same), len(common), "" if not diff else "; first differing updates: %s" % diff[:6]))
