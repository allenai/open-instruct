#!/usr/bin/env python3
"""Does v5 score higher on the AI2D items whose image and question are in its training data?

  ai2d_leak_effect.py <leaked_items.json> <name>=<ai2d predictions.jsonl> ...      (first run is the one tested)

The leaked items are easier for every model, so the leaked-minus-clean gap of one run says nothing. The test is a
difference in differences: the first run's gain over a reference run that never trained on those rows, on leaked
items minus on clean items, with a bootstrap over items. Prediction order is the task's instance order (checked
through the transparent-rendering ids).
"""
import json
import random
import sys

from olmo_eval.evals.tasks.common.registry import get_task


def main():
  leak = json.load(open(sys.argv[1]))["AI2D:validation"]
  ids = [i.metadata.get("example_id", i.metadata.get("id")) for i in get_task("ai2d", None).instances]
  runs = {}
  for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    rows = sorted((json.loads(line) for line in open(path)), key=lambda r: r["doc_id"])
    assert len(rows) == len(ids)
    for r, i in zip(rows, ids):
      m = r["instance_metrics"]
      assert ("mc_ai2d_transparent" in m and "mc_ai2d_opaque" not in m) == str(i).endswith("_transparent"), "item order differs"
    runs[name] = [r["instance_metrics"]["mc_ai2d"]["mc_ai2d"] for r in rows]
  flag = [i in leak for i in ids]
  n_leak = sum(flag)
  out = {"items": len(ids), "leaked_items": n_leak, "runs": {}, "difference_in_differences": {}}
  for name, sc in runs.items():
    a = [s for s, f in zip(sc, flag) if f]
    b = [s for s, f in zip(sc, flag) if not f]
    out["runs"][name] = {"all": round(100 * sum(sc) / len(sc), 2), "leaked": round(100 * sum(a) / len(a), 2), "clean": round(100 * sum(b) / len(b), 2)}
  first = next(iter(runs))
  rng = random.Random(0)
  for ref in list(runs)[1:]:
    la = [x - y for x, y, f in zip(runs[first], runs[ref], flag) if f]
    ca = [x - y for x, y, f in zip(runs[first], runs[ref], flag) if not f]
    d = 100 * (sum(la) / len(la) - sum(ca) / len(ca))
    boots = sorted(100 * (sum(rng.choices(la, k=len(la))) / len(la) - sum(rng.choices(ca, k=len(ca))) / len(ca)) for _ in range(10000))
    out["difference_in_differences"][f"{first} minus {ref}"] = {
        "gain_on_leaked": round(100 * sum(la) / len(la), 2), "gain_on_clean": round(100 * sum(ca) / len(ca), 2),
        "excess_on_leaked": round(d, 2), "ci95": [round(boots[250], 2), round(boots[9749], 2)],
        "effect_on_ai2d_score": round(d * n_leak / len(ids), 2)}
  print(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
