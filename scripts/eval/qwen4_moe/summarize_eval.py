"""Summarize an olmo-eval output directory from the Qwen4 HTTP eval job.

Per task: metrics, instances, draws, cap-hit (finish_reason "length"), empty scored texts,
think tags left in scored text, generated-token statistics, and a few sampled transcripts
(scored text only; the reasoning stays on the server side of the split).

usage: python summarize_eval.py OE_DIR OUT.json
"""

import glob
import json
import os
import random
import statistics
import sys


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_task(path):
    rows = load_jsonl(path)
    outs = [o for r in rows for o in r.get("model_output", [])]
    finish = {}
    for o in outs:
        finish[o.get("finish_reason")] = finish.get(o.get("finish_reason"), 0) + 1
    tokens = [o["num_tokens"] for o in outs if isinstance(o.get("num_tokens"), int)]
    empty = [o for o in outs if not (o.get("text") or "").strip()]
    leaks = [o for o in outs if "<think>" in (o.get("text") or "") or "</think>" in (o.get("text") or "")]
    stop_empty = [o for o in empty if o.get("finish_reason") != "length"]
    length_nonempty = [o for o in outs if o.get("finish_reason") == "length" and (o.get("text") or "").strip()]
    rng = random.Random(0)
    samples = []
    for r in rng.sample(rows, min(4, len(rows))):
        o = rng.choice(r["model_output"])
        samples.append(
            {
                "native_id": r.get("native_id"),
                "label": r.get("label"),
                "finish_reason": o.get("finish_reason"),
                "num_tokens": o.get("num_tokens"),
                "extracted_answer": o.get("extracted_answer"),
                "text": (o.get("text") or "")[:3000],
            }
        )
    return {
        "file": os.path.basename(path),
        "instances": len(rows),
        "draws": len(outs),
        "finish_reasons": finish,
        "cap_hit": round(finish.get("length", 0) / len(outs), 4) if outs else None,
        "empty_scored_text": len(empty),
        "empty_without_length_finish": len(stop_empty),
        "length_finish_with_text": len(length_nonempty),
        "think_tag_in_scored_text": len(leaks),
        "gen_tokens_mean": round(statistics.mean(tokens), 1) if tokens else None,
        "gen_tokens_total": sum(tokens),
        "gen_tokens_max": max(tokens) if tokens else None,
        "samples": samples,
    }


def main():
    oe, out = sys.argv[1], sys.argv[2]
    summary = {"tasks": []}
    metrics_path = os.path.join(oe, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        summary["metrics"] = [
            {k: t.get(k) for k in ("task", "metrics", "num_instances", "primary_metric")} for t in m.get("tasks", [])
        ]
    for path in sorted(glob.glob(os.path.join(oe, "predictions", "*", "*-predictions.jsonl"))):
        summary["tasks"].append(summarize_task(path))
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    printable = json.loads(json.dumps(summary))
    for t in printable["tasks"]:
        t.pop("samples")
    print(json.dumps(printable, indent=1))


if __name__ == "__main__":
    main()
