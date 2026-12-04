"""gpqa.py <out extras.json> <model>=<exp id>=<result dir> ...: GPQA Diamond x8 at 65,536 as an extra dashboard row (outside the test suite)."""
import json, sys, glob
cells = []
for a in sys.argv[2:]:
    model, ex, d = a.split("=")
    f, = glob.glob(d + "/predictions/*/gpqa_diamond_cot_*-predictions.jsonl")
    v, cap, n = {}, 0, 0
    for l in open(f):
        r = json.loads(l); outs = r["model_output"]
        assert len(outs) == 8, len(outs)
        v[r["native_id"]] = sum(o["sample_metrics"]["exact_match"]["exact_match"] for o in outs) / len(outs)
        cap += sum(o.get("finish_reason") == "length" for o in outs); n += len(outs)
    assert len(v) == 198, len(v)
    cells.append({"model": model, "spec": "gpqa_diamond:cot:x8", "budget": 65536, "value": sum(v.values()) / len(v), "cap_hit": cap / n, "n": len(v), "eval_id": ex, "vec": v})
    print(model, round(100 * cells[-1]["value"], 2), "cap-hit", round(100 * cap / n, 2))
json.dump({"meta": {"gpqa_diamond:cot:x8": {"eval": "GPQA Diamond (8 draws, extra)", "group": "Knowledge", "unit": "%", "order": 6.2, "spec": "gpqa_diamond:cot:x8"}}, "cells": cells}, open(sys.argv[1], "w"))
