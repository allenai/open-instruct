#!/usr/bin/env python3
"""For the pair check: eval image md5 -> the questions the eval asks on that image.

Writes eval_item_questions.json.gz: {md5: [[benchmark, split, eval item id, normalized question], ...]}. No image is read: the md5 of
each eval image comes from the part files written by build_eval_ref_v2.py. Run with the olmo-eval PYTHONPATH.
"""
import collections
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np

from build_eval_ref_v2 import PARTS_DIR, PLAN, question_variants
from leakhash import norm_q

OUT = Path("/weka/oe-training-default/jasonr/leakcheck/eval_item_questions.json.gz")
SKIP = {"olmOCRBench", "CCOCR", "DenseCaption", "OmniDocBench", "PointBench"}  # one fixed prompt, or not in the suite
SKIP_SPLITS = {("SACoGold", "test-all")}  # not scored; 166,766 examples
TASK_FOR_SPECIAL = {"saco_4k": "sa_co_gold_point_4k_mp"}


def part_md5(family, split):
    with np.load(PARTS_DIR / f"{family}__{split}.npz", allow_pickle=True) as z:
        m = collections.defaultdict(list)
        for r, md5 in zip(z["ref"].tolist(), z["md5"].tolist()):
            m[r].append(md5)
    return m


def main():
    import olmo_eval.evals.vision.benchmarks  # noqa: F401
    from olmo_eval.evals.tasks.common.registry import get_task
    from olmo_eval.evals.vision.data.paths import torch_datasets_dir

    out = collections.defaultdict(set)
    stats = {}
    for family, split, how, *_ in PLAN:
        if family in SKIP or (family, split) in SKIP_SPLITS:
            continue
        kind, _, arg = how.partition(":")
        if arg in TASK_FOR_SPECIAL:
            kind, arg = "task", TASK_FOR_SPECIAL[arg]
        ref_md5 = part_md5(family, split)
        n = 0

        def add(ref_key, qs, item, minlen=8):
            nonlocal n
            for md5 in ref_md5.get(ref_key, ()):
                for q in qs:
                    nq = norm_q(q)
                    if len(nq) >= minlen:
                        out[md5].add((family, split, str(item), nq[:300]))
                        n += 1

        if kind == "task":
            for inst in get_task(arg, None).instances:
                md = inst.metadata
                eid = md.get("example_id", md.get("id"))
                cands = []
                if md.get("image") is not None:
                    cands.append(md["image"])
                if md.get("image_path") is not None:
                    cands.append(str(md["image_path"]))
                v = md.get("images")
                if v is not None:
                    cands.extend([v] if callable(v) else list(v))
                qs = question_variants(inst)
                # pointing and counting prompts are templates around a target phrase: compare the phrase itself
                labs = [md["label"]] if isinstance(md.get("label"), str) else []
                m = re.match(r"how many (.+?) are there", str(inst.question).lower())
                if m:
                    labs.append(m.group(1))
                for k, c in enumerate(cands):
                    key = str(c) if isinstance(c, (str, os.PathLike)) else f"{arg}#{eid}#{k}"
                    add(key, qs, eid)
                    add(key, labs, eid, minlen=3)
        elif arg == "vqa2_all":
            from olmo_eval.evals.vision.benchmarks.vqa2 import _resolve_coco_image

            for it in json.load(open(torch_datasets_dir() / "vqa2" / "molmo_val.json")):
                for q in it["messages"]:
                    add(_resolve_coco_image(it["image"]), [q["question"]], q["question_id"])
        elif arg == "textvqa_test":
            src = torch_datasets_dir() / "text_vqa"
            for it in json.load(open(src / "TextVQA_0.5.1_test.json"))["data"]:
                sub = "train_images" if it["set_name"] != "test" else "test_images"
                add(str(src / sub / f"{it['image_id']}.jpg"), [it["question"]], it.get("question_id"))
        elif arg.startswith("charxiv:"):
            import pyarrow.parquet as pq

            sp = arg.split(":")[1]
            f = sorted(Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--princeton-nlp--CharXiv/snapshots")).glob(f"*/{sp}.parquet"))[-1]
            t = pq.read_table(f, columns=["reasoning_q", "original_id"])
            for i, (q, oid) in enumerate(zip(t.column("reasoning_q").to_pylist(), t.column("original_id").to_pylist())):
                add(f"charxiv:{sp}#{oid}#{i}", [q] if isinstance(q, str) else [], f"{oid}#{i}")
        elif arg == "math_vista_test":
            import datasets

            ds = datasets.load_dataset("AI4Math/MathVista", split="test").remove_columns(["decoded_image"])
            for pid, q in zip(ds["pid"], ds["question"]):
                add(f"math_vista:test#{pid}", [q] if isinstance(q, str) else [], pid)
        stats[f"{family}:{split}"] = n
        print(family, split, n, flush=True)
    with gzip.open(OUT, "wt") as fh:
        json.dump({k: sorted(v) for k, v in out.items()}, fh)
    print("images with questions:", len(out))


if __name__ == "__main__":
    main()
