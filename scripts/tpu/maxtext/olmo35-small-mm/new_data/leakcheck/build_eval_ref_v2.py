#!/usr/bin/env python3
"""Build the complete eval reference list (v2) for the test-leak check on training data.

Every benchmark is enumerated through the loader the eval itself uses (olmo-eval branch
jasonr/gui-pointing-benchmarks, src/olmo_eval/evals/vision/benchmarks), so the list equals what we score.
Rustin's 106,623 entries are kept as they are and new entries are appended.

Run:
  HF_HUB_OFFLINE=1 PYTHONPATH=/root/olmo-eval-gui/src:/weka/oe-training-default/jasonr/leakcheck/scripts \
      /root/olmo-eval/.venv/bin/python build_eval_ref_v2.py [--only FAMILY ...] [--procs 30]

Outputs (in /weka/oe-training-default/jasonr/leakcheck):
  eval_ref_v2.npz            dhash, md5, label (Rustin's format) + md5_only, thumb_idx
  eval_ref_v2_thumbs.npz     32x32 grayscale thumbnails and sizes of every image hashed here (verification only)
  eval_questions_v2.json     normalized question -> label
  eval_ref_v2_items.jsonl.gz one line per hashed eval image (which item each hash came from)
  manifest.json              per benchmark: loader, split, items, images expected, hashed, failures
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from leakhash import THUMB, norm_q, signatures, to_images

OUT_DIR = Path("/weka/oe-training-default/jasonr/leakcheck")
PARTS_DIR = OUT_DIR / "parts"
RUSTIN_NPZ = Path("/weka/oe-training-default/rustin/mmsft/v5_data/contam/eval_hashes_all.npz")
RUSTIN_Q = Path("/weka/oe-training-default/rustin/mmsft/v5_data/contam/eval_questions.json")
MIN_Q = 30  # Rustin's threshold on the normalized question length

# family, split, how, scored (part of what our suite reports), md5_only (rendered document pages), questions
PLAN = [
    ("AI2D", "validation", "task:ai2d", True, False, True),
    ("AI2D", "test", "task:ai2d:test", False, False, True),
    ("InfoVQA", "validation", "task:info_qa", True, False, True),
    ("InfoVQA", "test", "task:info_qa:test", False, False, True),
    ("DocVQA", "validation", "task:doc_qa", True, False, True),
    ("DocVQA", "test", "task:doc_qa:test", False, False, True),
    ("ChartQA", "validation", "task:chart_qa", True, False, True),
    ("ChartQA", "test", "task:chart_qa:test", False, False, True),
    ("TextVQA", "validation", "task:text_vqa", True, False, True),
    ("TextVQA", "test", "special:textvqa_test", False, False, False),
    ("VQAv2", "validation-sample8192", "task:vqa2", True, False, False),
    ("VQAv2", "validation-all", "special:vqa2_all", False, False, False),
    ("RealWorldQA", "test", "task:real_world_qa", True, False, True),
    ("CountBenchQA", "test", "task:countbench_qa", True, False, False),
    ("PixMoCount", "validation", "task:pixmo_count", True, False, False),
    ("PixMoCount", "test", "task:pixmo_count:test", False, False, False),
    ("MMMU", "validation", "task:mmmu", True, False, True),
    ("MMMU_Pro", "test", "task:mmmu_pro", True, False, True),
    ("MuirBench", "test", "task:muir_bench", True, False, False),
    ("MMIU", "test", "task:mmiu", True, False, False),
    ("BLINK", "validation", "task:blink", True, False, False),
    ("PixMoPoints", "test", "task:pixmo_points_eval_mp", True, False, False),
    ("SACoGold", "test-4k-sample", "special:saco_4k", True, False, False),
    ("SACoGold", "test-all", "special:saco_all", False, False, False),
    ("olmOCRBench", "test", "special:olmocr_bench", True, True, False),
    ("CCOCR", "test-multi-scene-en", "task:cc_ocr_multi_scene_en", True, False, False),
    ("CCOCR", "test-multi-scene-all", "task:cc_ocr_multi_scene", False, False, False),
    ("DenseCaption", "test", "task:dense_caption", True, False, False),
    ("CharXiv", "validation", "special:charxiv:val", False, False, True),
    ("CharXiv", "test", "special:charxiv:test", False, False, True),
    ("MathVista", "testmini", "task:math_vista", False, False, True),
    ("MathVista", "test", "special:math_vista_test", False, False, True),
    ("OmniDocBench", "v1.6", "task:omnidocbench", False, True, False),
    ("OmniDocBench", "v1.5", "task:omnidocbench_v15", False, True, False),
    ("ScreenSpotV2", "test", "task:screen_spot_v2", False, False, True),
    ("ScreenSpotPro", "test", "task:screen_spot_pro", False, False, True),
    ("OSWorldG", "test", "task:os_world_g", False, False, True),
    ("PointBench", "test", "task:point_bench", False, False, False),
]

_REFS: list = []  # (ref_id, payload); set before the fork so workers inherit it without pickling


def _work(i: int):
    ref_id, payload = _REFS[i]
    try:
        ims = to_images(payload)
        if not ims:
            return i, [], "no image returned"
        out = []
        for k, im in enumerate(ims):
            for variant, d, m, w, h, t in signatures(im):
                out.append((k, variant, d, m, w, h, t))
        return i, out, None
    except Exception as e:  # recorded in the manifest, never dropped silently
        return i, [], f"{type(e).__name__}: {str(e)[:200]}"


def hash_refs(refs: list, procs: int):
    global _REFS
    _REFS = refs
    results = [None] * len(refs)
    if not refs:
        return results
    ctx = mp.get_context("fork")
    with ctx.Pool(min(procs, max(1, len(refs)))) as pool:
        for i, out, err in pool.imap_unordered(_work, range(len(refs)), chunksize=4):
            results[i] = (out, err)
    _REFS = []
    return results


def question_variants(inst) -> set[str]:
    out = set()
    md = inst.metadata
    for k in ("original_question", "query", "instruction"):
        v = md.get(k)
        if isinstance(v, str):
            out.add(v)
    q = inst.question if isinstance(inst.question, str) else None
    if q:
        q1 = re.sub(r"^[a-z0-9_]+:\s+", "", q)  # style tag such as "doc_qa: "
        out.add(q1.split("\n")[0])
    return out


def refs_from_task(spec: str, overrides=None):
    from olmo_eval.evals.tasks.common.registry import get_task

    task = get_task(spec, overrides)
    insts = list(task.instances)
    refs, seen, questions, no_image = [], set(), [], 0
    for inst in insts:
        md = inst.metadata
        eid = md.get("example_id", md.get("id"))
        cands = []
        if md.get("image") is not None:
            cands.append(md["image"])
        if md.get("image_path") is not None:
            cands.append(str(md["image_path"]))
        v = md.get("images")
        if v is not None:
            if callable(v):
                cands.append(v)
            else:
                cands.extend(list(v))
        if not cands:
            no_image += 1
        for k, c in enumerate(cands):
            if isinstance(c, (str, os.PathLike)):
                p = str(c)
                if p in seen:
                    continue
                seen.add(p)
                refs.append((p, p))
            else:
                refs.append((f"{spec}#{eid}#{k}", c))
        questions.append(question_variants(inst))
    return len(insts), refs, questions, no_image, f"olmo-eval task {spec} (split {getattr(task.config.split, 'value', task.config.split)})"


def refs_special(name: str):
    from olmo_eval.evals.vision.data.paths import torch_datasets_dir

    td = torch_datasets_dir()
    if name == "textvqa_test":
        src = td / "text_vqa"
        data = json.load(open(src / "TextVQA_0.5.1_test.json"))["data"]
        paths = sorted({str(src / ("train_images" if it["set_name"] != "test" else "test_images") / f"{it['image_id']}.jpg") for it in data})
        return len(data), [(p, p) for p in paths], [], 0, f"{src}/TextVQA_0.5.1_test.json (same path rule as the text_vqa task)"
    if name == "vqa2_all":
        from olmo_eval.evals.vision.benchmarks.vqa2 import _resolve_coco_image

        data = json.load(open(td / "vqa2" / "molmo_val.json"))
        nq = sum(len(it["messages"]) for it in data)
        paths = sorted({_resolve_coco_image(it["image"]) for it in data})
        return nq, [(p, p) for p in paths], [], 0, f"{td}/vqa2/molmo_val.json, every image (the vqa2 task draws its 8,192 questions from it)"
    if name in ("saco_4k", "saco_all"):
        from olmo_eval.evals.vision.benchmarks.sa_co_gold import _load_gold_examples

        ex = _load_gold_examples(4096 if name == "saco_4k" else None)
        paths = sorted({e["image"] for e in ex})
        return len(ex), [(p, p) for p in paths], [], 0, "sa_co_gold._load_gold_examples(%s)" % ("4096 per subset" if name == "saco_4k" else "all")
    if name == "olmocr_bench":
        import functools

        from olmo_eval.evals.vision.benchmarks import olmocr_bench as ob

        bench_dir = ob._bench_data_dir()
        pdf_dir = bench_dir / "pdfs"
        dim = ob.OlmOcrBenchTask.target_longest_image_dim if hasattr(ob, "OlmOcrBenchTask") else 2048
        pdfs = sorted(pdf_dir.rglob("*.pdf"))
        refs = [(p.relative_to(pdf_dir).as_posix(), functools.partial(ob._render_pdf_page, str(p), dim)) for p in pdfs]
        return len(pdfs), refs, [], 0, f"olmocr_bench._bench_data_dir()/pdfs, each PDF rendered with _render_pdf_page at longest side {dim} (as the eval does)"
    if name.startswith("charxiv:"):
        import pyarrow.parquet as pq

        split = name.split(":")[1]
        snap = Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--princeton-nlp--CharXiv/snapshots"))
        files = sorted(snap.glob(f"*/{split}.parquet"))
        if not files:
            raise FileNotFoundError(f"no CharXiv {split}.parquet under {snap}")
        tbl = pq.read_table(files[-1])
        cols = tbl.column_names
        imgs = tbl.column("image").to_pylist()
        rq = tbl.column("reasoning_q").to_pylist() if "reasoning_q" in cols else [None] * len(imgs)
        ids = tbl.column("original_id").to_pylist() if "original_id" in cols else list(range(len(imgs)))
        refs = [(f"charxiv:{split}#{ids[i]}#{i}", imgs[i]) for i in range(len(imgs))]
        return len(imgs), refs, [{q} if isinstance(q, str) else set() for q in rq], 0, f"{files[-1]} (the file datasets.load_dataset('princeton-nlp/CharXiv', split='{'validation' if split == 'val' else split}') reads)"
    if name == "math_vista_test":
        import datasets

        from olmo_eval.evals.vision.data.images import lazy_hf_image

        ds = datasets.load_dataset("AI4Math/MathVista", split="test")
        nd = ds.cast_column("decoded_image", datasets.Image(decode=False))
        qs = ds["question"] if "question" in ds.column_names else [None] * len(ds)
        pids = ds["pid"]
        refs = [(f"math_vista:test#{pids[i]}", lazy_hf_image(nd, i, "decoded_image")) for i in range(len(nd))]
        return len(nd), refs, [{q} if isinstance(q, str) else set() for q in qs], 0, "datasets.load_dataset('AI4Math/MathVista', split='test'), decoded_image column (as the math_vista task reads testmini)"
    raise KeyError(name)


GENERIC_Q = 5  # a question shared by this many examples of one split is a template, not an example-specific question


def filtered_questions(questions, family, split):
    """normalized question -> label, without templates (e.g. MMMU-Pro vision's fixed instruction, shared by 1,730 examples)."""
    count = collections.Counter()
    for qs in questions:
        for nq in {norm_q(q) for q in qs}:
            if len(nq) >= MIN_Q:
                count[nq] += 1
    qmap = {nq: f"{family}:{split}:v2" for nq, c in count.items() if c < GENERIC_Q}
    return qmap, len(count) - len(qmap)


def requestion_part(family, split, how, pj, pz):
    """Recompute only the question keys of a finished part (no image is read)."""
    kind, _, arg = how.partition(":")
    _, _, questions, _, _ = refs_from_task(arg) if kind == "task" else refs_special(arg)
    qmap, q_generic = filtered_questions(questions, family, split)
    with np.load(pz, allow_pickle=True) as zf:
        arrays = {name: zf[name] for name in zf.files}
    arrays["qkeys"] = np.array(list(qmap.keys()), dtype=object)
    np.savez_compressed(pz, **arrays)
    part = json.loads(pj.read_text())
    part.update(questions_indexed=len(qmap), questions_dropped_as_generic=q_generic)
    pj.write_text(json.dumps(part, indent=1))
    return part


def build_part(family, split, how, scored, md5_only, want_q, procs):
    t0 = time.time()
    part = {"family": family, "split": split, "how": how, "scored_by_our_suite": scored, "md5_only": md5_only}
    try:
        kind, _, arg = how.partition(":")
        n_items, refs, questions, no_image, loader = refs_from_task(arg) if kind == "task" else refs_special(arg)
    except Exception as e:
        part.update(status="not_covered", error=f"{type(e).__name__}: {str(e)[:400]}", trace=traceback.format_exc(limit=4))
        return part, None
    res = hash_refs(refs, procs)
    rows, failures = [], []
    for (ref_id, _), (out, err) in zip(refs, res):
        if err:
            failures.append({"ref": ref_id, "error": err})
        for k, variant, d, m, w, h, t in out:
            rows.append((ref_id, k, variant, d, m, w, h, t))
    qmap, q_generic = filtered_questions(questions, family, split) if want_q else ({}, 0)
    n_fail = len(failures) + no_image
    part.update(
        status="ok",
        loader=loader,
        items=n_items,
        items_without_image=no_image,
        image_refs_expected=len(refs),
        image_refs_failed=len(failures),
        images_hashed=sum(1 for r in rows if r[2] == ""),
        exif_variants=sum(1 for r in rows if r[2] == "exif"),
        failure_rate=round(n_fail / max(1, len(refs) + no_image), 5),
        incomplete=bool(n_fail / max(1, len(refs) + no_image) > 0.01),
        failures=failures[:40],
        questions_indexed=len(qmap),
        questions_dropped_as_generic=q_generic,
        seconds=round(time.time() - t0, 1),
    )
    return part, (rows, qmap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="families to (re)build; others are loaded from parts/")
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--questions-only", action="store_true", help="recompute question keys of finished parts, then assemble")
    args = ap.parse_args()
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    import olmo_eval
    import olmo_eval.evals.vision.benchmarks  # noqa: F401  (registers the tasks)

    print("olmo_eval from", olmo_eval.__file__, flush=True)
    manifest_parts = []
    for family, split, how, scored, md5_only, want_q in PLAN:
        key = f"{family}__{split}".replace("/", "_")
        pj, pz = PARTS_DIR / f"{key}.json", PARTS_DIR / f"{key}.npz"
        if args.questions_only:
            if want_q and pj.exists() and json.loads(pj.read_text()).get("status") == "ok":
                part = requestion_part(family, split, how, pj, pz)
                print(f"{family:14s} {split:22s} questions={part['questions_indexed']} dropped_generic={part['questions_dropped_as_generic']}", flush=True)
            manifest_parts.append(json.loads(pj.read_text()))
            continue
        rebuild = not args.assemble_only and (args.only is None or family in args.only)
        if not rebuild and pj.exists():
            manifest_parts.append(json.loads(pj.read_text()))
            continue
        if not rebuild:
            manifest_parts.append({"family": family, "split": split, "how": how, "status": "not_built"})
            continue
        part, payload = build_part(family, split, how, scored, md5_only, want_q, args.procs)
        if payload is not None:
            rows, qmap = payload
            np.savez_compressed(
                pz,
                ref=np.array([r[0] for r in rows], dtype=object),
                k=np.array([r[1] for r in rows], dtype=np.int32),
                variant=np.array([r[2] for r in rows]),
                dhash=np.array([r[3] for r in rows], dtype=np.uint64),
                md5=np.array([r[4] for r in rows]),
                wh=np.array([(r[5], r[6]) for r in rows], dtype=np.int32).reshape(-1, 2),
                thumb=np.frombuffer(b"".join(r[7] for r in rows), dtype=np.uint8).reshape(-1, THUMB, THUMB),
                qkeys=np.array(list(qmap.keys()), dtype=object),
            )
        pj.write_text(json.dumps(part, indent=1))
        manifest_parts.append(part)
        print(f"{family:14s} {split:22s} {part.get('status'):11s} items={part.get('items')} refs={part.get('image_refs_expected')} "
              f"hashed={part.get('images_hashed')} failed={part.get('image_refs_failed')} {part.get('seconds')}s {part.get('error', '')}", flush=True)

    # ---- assemble: Rustin's entries first, unchanged, then every new (dhash, md5) pair ----
    base = np.load(RUSTIN_NPZ, allow_pickle=True)
    D = base["dhash"].astype(np.uint64).tolist()
    M = base["md5"].tolist()
    L = base["label"].tolist()
    n_base = len(D)
    md5_only = [False] * n_base
    thumb_idx = [-1] * n_base
    pair_pos = {(d, m): i for i, (d, m) in enumerate(zip(D, M))}
    base_md5 = set(M)
    thumbs, whs = [], []
    Q = json.loads(RUSTIN_Q.read_text())
    n_q_base = len(Q)
    items_out = gzip.open(OUT_DIR / "eval_ref_v2_items.jsonl.gz", "wt")
    for part in manifest_parts:
        if part.get("status") != "ok":
            continue
        key = f"{part['family']}__{part['split']}".replace("/", "_")
        with np.load(PARTS_DIR / f"{key}.npz", allow_pickle=True) as zf:
            z = {name: zf[name] for name in zf.files}  # read each array once (NpzFile re-reads on every access)
        # rendered document pages carry ":md5only" in the label as well as md5_only=True
        label = f"{part['family']}:{part['split']}:v2" + (":md5only" if part["md5_only"] else "")
        in_base_md5 = in_base_pair = added = 0
        seen_here = set()
        for i in range(len(z["dhash"])):
            d, m, variant = int(z["dhash"][i]), str(z["md5"][i]), str(z["variant"][i])
            items_out.write(json.dumps({"label": label, "ref": str(z["ref"][i]), "k": int(z["k"][i]), "variant": variant,
                                        "dhash": f"{d:016x}", "md5": m, "wh": z["wh"][i].tolist()}) + "\n")
            if (d, m) in seen_here:
                continue
            seen_here.add((d, m))
            if variant == "" and m in base_md5:
                in_base_md5 += 1
            pos = pair_pos.get((d, m))
            if pos is None:
                pos = len(D)
                pair_pos[(d, m)] = pos
                D.append(d)
                M.append(m)
                L.append(label + ("-exif" if variant == "exif" else ""))
                md5_only.append(bool(part["md5_only"]))
                thumb_idx.append(-1)
                added += 1
            else:
                in_base_pair += 1 if pos < n_base else 0
            if thumb_idx[pos] < 0:
                thumb_idx[pos] = len(thumbs)
                thumbs.append(z["thumb"][i])
                whs.append(z["wh"][i])
        nq_added = 0
        for nq in z["qkeys"].tolist():
            if nq not in Q:
                Q[nq] = label
                nq_added += 1
        part.update(unique_hashes=len(seen_here), already_in_old_list_md5=in_base_md5, already_in_old_list_pair=in_base_pair,
                    entries_added=added, questions_added=nq_added)
    items_out.close()

    np.savez_compressed(
        OUT_DIR / "eval_ref_v2.npz",
        dhash=np.array(D, dtype=np.uint64),
        md5=np.array(M),
        label=np.array(L),
        md5_only=np.array(md5_only, dtype=bool),
        thumb_idx=np.array(thumb_idx, dtype=np.int32),
    )
    np.savez_compressed(
        OUT_DIR / "eval_ref_v2_thumbs.npz",
        thumb=np.stack(thumbs).astype(np.uint8) if thumbs else np.zeros((0, THUMB, THUMB), np.uint8),
        wh=np.array(whs, dtype=np.int32).reshape(-1, 2),
    )
    (OUT_DIR / "eval_questions_v2.json").write_text(json.dumps(Q))
    manifest = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "old_list": {"path": str(RUSTIN_NPZ), "entries": n_base, "questions": n_q_base},
        "new_list": {"path": str(OUT_DIR / "eval_ref_v2.npz"), "entries": len(D), "entries_added": len(D) - n_base,
                     "questions": len(Q), "questions_added": len(Q) - n_q_base, "entries_with_thumbnail": int(sum(1 for t in thumb_idx if t >= 0))},
        "hashing": "hash_pil and norm_q copied from Rustin's build_eval_index.py; PIL " + __import__("PIL").__version__,
        "md5_only_note": "entries with md5_only=True are rendered document pages (olmOCR-Bench, OmniDocBench): compare by exact md5 or "
                         "by thumbnail, not by dHash distance, which over-matches on pages of text (H314 Amendment 2)",
        "format": {
            "eval_ref_v2.npz": "dhash uint64, md5 <U32, label str: the same three arrays as Rustin's eval_hashes_all.npz, whose 106,623 "
                               "entries come first and unchanged (same order). Two extra arrays, same length: md5_only (bool) and "
                               "thumb_idx (int32 row in eval_ref_v2_thumbs.npz, -1 when the entry was not re-hashed here).",
            "labels": "old entries keep Rustin's labels; new entries are '<Benchmark>:<split>:v2', with ':md5only' appended for rendered "
                      "document pages and '-exif' when the entry is the EXIF-rotated form of an image. An image that was already in the "
                      "old list keeps its old label and gets no new entry (dedupe key is (dhash, md5), first label wins), so per-benchmark "
                      "membership is in eval_ref_v2_items.jsonl.gz, not in the labels.",
            "eval_questions_v2.json": "normalized question -> label; Rustin's 39,439 keys unchanged, new keys added only for "
                                      "example-specific questions (not for templated prompts such as counting, pointing, OCR, captioning, "
                                      "or for VQA v2, whose questions are generic).",
        },
        "counts_explained": "items = eval examples the loader yields; image_refs_expected = image references those examples expose "
                            "(one reference can hold several images; file paths are counted once); images_hashed = images hashed; "
                            "unique_hashes includes EXIF variants; already_in_old_list_md5 = of those, already in the old list.",
        "document_page_calibration": "olmOCR-Bench, 240 pages re-rendered at 1024 and 1536 px against the 2048 px render the eval uses: md5 "
                                     "identical 0 of 480; dHash distance up to 6; 32x32 thumbnail mean absolute difference at most 0.79 for "
                                     "the same page and at least 1.94 for the closest different page; 106 of 1,403 pages have a different "
                                     "page within dHash 4. So for document pages use exact md5 or thumbnail difference <= 1.5, not dHash. "
                                     "Against the training loader's renderer (pypdfium2, random size 1024-2048) the same page has "
                                     "thumbnail difference 0.47 at the median, 1.3 at the 95th percentile and 4.1 at the 99th (closest "
                                     "different page at least 2.4), so about 4% of re-rendered pages are missed at 1.5.",
        "benchmarks": manifest_parts,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"ASSEMBLED entries {n_base} -> {len(D)} (+{len(D) - n_base}); questions {n_q_base} -> {len(Q)}", flush=True)
    for p in manifest_parts:
        print(f"  {p['family']:14s} {p['split']:22s} {p.get('status'):11s} items={p.get('items')} refs={p.get('image_refs_expected')} hashed={p.get('images_hashed')} "
              f"failed={p.get('image_refs_failed')} unique={p.get('unique_hashes')} in_old_md5={p.get('already_in_old_list_md5')} added={p.get('entries_added')} "
              f"{'INCOMPLETE' if p.get('incomplete') else ''}", flush=True)


if __name__ == "__main__":
    main()
