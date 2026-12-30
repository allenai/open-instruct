"""Re-judge saved dense captions with another GPT model (the caption judge's gpt-4o-2024-05-13 is gone).

    python3 rejudge.py <model> <out dir> <label>=<predictions.jsonl> ...

OpenAI retired gpt-4o-2024-05-13 on 2026-10-23 (404 "deprecated" from about 2-4 PM PT), so every
stage-1 caption job since then scores 0. This scores the captions a job already saved
(dense_caption_captioner predictions) with olmo-eval's own judge, DenseCaptionJudgeScorer at our
checkout, changing only its model and its cache folder (ours, so the shared gpt4-cache is never
written). Reference data and aggregation follow olmo-eval's dense_caption task: the canonical
statements and transcripts are joined by image URL, and the score is the mean of recall and
consistency over their valid examples, x100.

Runs in a Beaker job with OPENAI_API_KEY from the team secret; writes <out dir>/<label>.json.
Validation without API calls: REJUDGE_CACHE=<the shared gpt4-cache> REJUDGE_CACHE_ONLY=1 and the old
model reproduce a job's own per-caption judge results (REJUDGE_LIMIT=<n> takes the first n captions).
"""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/weka/oe-training-default/rustin/olmo-eval/src")
from olmo_eval.common.execution.environment import ScoringContext  # noqa: E402
from olmo_eval.common.types import Instance, LMOutput  # noqa: E402
from olmo_eval.evals.vision.scoring import judges  # noqa: E402
from olmo_eval.evals.vision.scoring.judges import DenseCaptionJudgeScorer  # noqa: E402

EVAL_DIR = Path("/weka/oe-training-default/mm-olmo/dense_caption_eval")
TEST = Path("/weka/oe-training-default/mm-olmo/torch_datasets/pixmo_datasets/dense-caption-eval/test.jsonl")
CACHE = os.environ.get("REJUDGE_CACHE", "/weka/oe-training-default/rustin/mt-lr/judge_probe/cache")
CACHE_ONLY = os.environ.get("REJUDGE_CACHE_ONLY") == "1"
LIMIT = int(os.environ["REJUDGE_LIMIT"]) if os.environ.get("REJUDGE_LIMIT") else None
CONCURRENCY = 32
OUT_DIR = Path(".")  # set by main(); per-caption results go to <out dir>/<label>.captions.jsonl


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def references() -> dict[str, dict]:
    """Image id -> the judge's reference metadata, as dense_caption._build_instances builds it."""
    transcripts = {ex["image"]: ex["transcripts"] for ex in json.load(open(EVAL_DIR / "final-data.json"))}
    out = {}
    for line in open(TEST):
        rec = json.loads(line)
        url = rec["url"]
        mturk = EVAL_DIR / "mturk-eval-statements" / f"{sha256(url)}.json"
        if url in transcripts and mturk.exists():
            out[rec.get("image_id", sha256(url))] = {
                "url": url, "transcripts": transcripts[url],
                "mturk_statements": json.load(open(mturk))["canonical_statements"],
            }
    return out


async def judge(model: str, refs: dict, path: str) -> dict:
    # The judge keeps one AsyncOpenAI client per model at module level; one made in an earlier
    # asyncio.run is bound to that closed loop ("Event loop is closed" on its first call).
    judges._ASYNC_CLIENTS.clear()
    scorer = DenseCaptionJudgeScorer(model=model, cache_dir=CACHE, cache_only=CACHE_ONLY)
    context = ScoringContext()
    sem = asyncio.Semaphore(CONCURRENCY)
    records = [json.loads(line) for line in open(path)][:LIMIT]

    async def one(rec: dict) -> dict | None:
        ref = refs.get(rec["native_id"])
        if ref is None:
            return None
        out = rec["model_output"][0]
        output = LMOutput(text=out["text"], extracted_answer=out.get("extracted_answer"))
        async with sem:
            try:
                await scorer.ascore_with_context(Instance(question="long_caption:", metadata=ref), output, context)
            except Exception as e:  # an API error: the example counts as unjudged, like the runner
                print(f"  {rec['native_id'][:12]}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                return None
        result = dict(output.metadata["dense_caption_result"], native_id=rec["native_id"])
        old = rec.get("instance_metrics", {})
        result["old_recall"] = old.get("recall", {}).get("dense_caption_judge")
        result["old_consistency"] = old.get("consistency", {}).get("dense_caption_judge")
        return result

    results = await asyncio.gather(*(one(r) for r in records))
    judged = [r for r in results if r is not None]
    with open(f"{OUT_DIR}/{Path(path).parent.name}.captions.jsonl", "w") as f:
        for r in judged:
            f.write(json.dumps(r) + "\n")
    recall = [r["recall"] for r in judged if r.get("recall_valid")]
    cons = [r["consistency"] for r in judged if r.get("consistency_valid")]
    mean = lambda v: sum(v) / len(v) if v else 0.0
    return {"model": model, "predictions": path, "n_captions": len(records), "n_judged": len(judged),
            "n_recall_valid": len(recall), "n_consistency_valid": len(cons),
            "recall": 100 * mean(recall), "consistency": 100 * mean(cons),
            "avg": 100 * (mean(recall) + mean(cons)) / 2,
            # Per caption against the job's own judge results (equal when re-judging from its cache).
            "max_abs_diff_vs_job": max((abs(100 * r[k] - r[f"old_{k}"]) for r in judged
                                        for k in ("recall", "consistency")
                                        if r.get(f"{k}_valid") and r.get(f"old_{k}") is not None), default=None)}


def main() -> None:
    global OUT_DIR
    model, out_dir, pairs = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    OUT_DIR = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    refs = references()
    print(f"{len(refs)} reference images; judge {model}", flush=True)
    for pair in pairs:
        label, path = pair.split("=", 1)
        result = asyncio.run(judge(model, refs, path))
        json.dump(result, open(out_dir / f"{label}.json", "w"), indent=1)
        print(f"{label}: {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()
