#!/usr/bin/env python3
"""Re-score saved MathVista answers with olmo-eval's offline scorer (no API call).

    rescore_mathvista_offline.py LABEL PREDICTIONS.jsonl [OUT_DIR]

The default `math_vista` task extracts answers with gpt-4-0613, which OpenAI has retired: every answer that needs the
extraction step gets a scoring error and counts 0 (611 of 1,000 on v5's baseline job of 2026-12-30). This applies the
scorer of the `math_vista:offline` variant (letter matching for multiple choice, number parsing otherwise; the
normalisation and the comparison are the official ones) to the answers a job already saved. The model's answers do
not depend on the scorer, so the result is what a `math_vista:offline` job on the same export gives.
Writes OUT_DIR/LABEL.json and OUT_DIR/LABEL.items.jsonl (native_id, score). Run with a python that has pyarrow, `-I`.
"""
import importlib.util, json, sys, types
import pyarrow as pa

EVAL = "/root/olmo-eval-wt-v8x/src/olmo_eval/evals/vision/scoring"          # olmo-eval at jasonr/v8-sft-eval-screens
ARROW = ("/weka/oe-training-default/mm-olmo/hf_datasets/AI4Math___math_vista/default/0.0.0/"
         "2b6ad69445fbb5695c9b165475e8decdbeb97747/math_vista-testmini.arrow")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


for pkg in ("olmo_eval", "olmo_eval.evals", "olmo_eval.evals.vision", "olmo_eval.evals.vision.scoring"):
    sys.modules.setdefault(pkg, types.ModuleType(pkg))      # the two files below need nothing else from the package
load("olmo_eval.evals.vision.scoring.vqa_normalization", EVAL + "/vqa_normalization.py")
mv = load("olmo_eval.evals.vision.scoring.math_vista_offline", EVAL + "/math_vista_offline.py")


def main():
    label, pred = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else "/weka/oe-training-default/jasonr/v8-new-data/evals/mathvista_offline"
    cols = ["pid", "question_type", "answer_type", "choices", "precision", "answer"]
    with pa.memory_map(ARROW) as f:
        try:
            t = pa.ipc.open_stream(f).read_all()
        except pa.ArrowInvalid:
            f.seek(0); t = pa.ipc.open_file(f).read_all()
    meta = t.select(cols).to_pylist()
    rows = [json.loads(line) for line in open(pred)]
    assert len(rows) == len(meta) == 1000, (len(rows), len(meta))
    items, errs, by = [], 0, {}
    for r in rows:
        i = int(str(r["native_id"]).split("_")[-1]); m = meta[i]
        assert str(r["label"]) == str(m["answer"]), (r["native_id"], r["label"], m["answer"])    # the row order is the dataset's
        text = (r["model_output"][0].get("text") or "").strip()
        try:
            s = float(mv.math_vista_score_offline(text, question_type=m["question_type"], answer_type=m["answer_type"],
                                                  choices=list(m["choices"] or []), precision=m["precision"], target=m["answer"]))
        except (ValueError, TypeError, IndexError, KeyError):       # as MathVistaOfflineScorer: an unparseable answer is 0
            s, errs = 0.0, errs + 1
        items.append({"native_id": r["native_id"], "score": s, "job_score": r["instance_metrics"]["score"]["score"],
                      "job_scoring_error": bool(r["model_output"][0].get("scoring_errors"))})
        by.setdefault(m["question_type"], []).append(s)
    ok = [x for x in items if not x["job_scoring_error"]]
    res = {"label": label, "predictions": pred, "scorer": "math_vista_score_offline (olmo-eval jasonr/v8-sft-eval-screens)",
           "n": len(items), "score": sum(x["score"] for x in items) / len(items), "unparseable": errs,
           "by_question_type": {k: [len(v), sum(v) / len(v)] for k, v in by.items()},
           "job_scoring_errors": len(items) - len(ok),
           "agreement_where_the_job_scored": [sum(x["score"] == x["job_score"] for x in ok), len(ok)]}
    json.dump(res, open(f"{out}/{label}.json", "w"), indent=1)
    with open(f"{out}/{label}.items.jsonl", "w") as f:
        for x in items:
            f.write(json.dumps(x) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
