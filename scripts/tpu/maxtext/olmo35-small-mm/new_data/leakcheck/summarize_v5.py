#!/usr/bin/env python3
"""Per-benchmark summary of the v5 leak check, from v5/<source>.report.json and v5/<source>.flags.jsonl.gz.

For a training row and a benchmark split:
  exact     an image of the row has the same md5 (256x256 RGB resize) as an eval image of that split
  near      dHash distance <= 4 and 32x32 thumbnail mean absolute difference (MAD) <= 1.5 (document pages: same aspect
            ratio and MAD <= 1.5), and MAD <= 0.2 x the eval image's contrast: the same picture after resizing or re-encoding
  image     exact or near
  image_and_question   image, and a question the eval asks on that same eval image occurs (whole words, normalized) in a
            user turn of the row. For pointing and counting benchmarks the target phrase is compared instead of the
            templated prompt. Benchmarks with one fixed prompt (olmOCR-Bench, CC-OCR, Dense Caption) have no such column.
  probable  dHash <= 4 and MAD in (1.5, 6] (pages: (1.5, 2.5]): probably the same picture with an overlay, crop or re-scan
Benchmark membership of an eval image comes from eval_ref_v2_items.jsonl.gz, so an image shared by two benchmarks counts for both.
Writes v5/summary.json, v5/SUMMARY.md and v5/<source>.flagged_rows.json.
"""
import collections
import gzip
import json
import time
import traceback
from pathlib import Path

import numpy as np

LEAK = Path("/weka/oe-training-default/jasonr/leakcheck")
V5 = LEAK / "v5"
N_OLD = 106623
SUITE = [("AI2D", "AI2D", "validation"), ("DocVQA", "DocVQA", "validation"), ("InfoVQA", "InfoVQA", "validation"),
         ("ChartQA", "ChartQA", "validation"), ("TextVQA", "TextVQA", "validation"), ("VQA v2", "VQAv2", "validation-sample8192"),
         ("MMMU", "MMMU", "validation"), ("BLINK", "BLINK", "validation"), ("PixMo-Count", "PixMoCount", "validation"),
         ("CountBench", "CountBenchQA", "test"), ("RealWorldQA", "RealWorldQA", "test"), ("MuirBench", "MuirBench", "test"),
         ("MMIU", "MMIU", "test"), ("MMMU-Pro", "MMMU_Pro", "test"), ("PixMo-Points", "PixMoPoints", "test"),
         ("SA-Co Gold 4k", "SACoGold", "test-4k-sample"), ("olmOCR-Bench", "olmOCRBench", "test"),
         ("CC-OCR", "CCOCR", "test-multi-scene-en"), ("Dense Caption", "DenseCaption", "test")]
FIXED_PROMPT = {"olmOCRBench", "CCOCR", "DenseCaption", "OmniDocBench", "PointBench"}
NO_QUESTIONS = FIXED_PROMPT | {"old-list"}
CANON = (("mmiu", "MMIU"), ("blink", "BLINK"), ("muirbench", "MuirBench"), ("realworldqa", "RealWorldQA"), ("countbench", "CountBenchQA"),
         ("mmmu_pro", "MMMU_Pro"), ("mmmu", "MMMU"), ("mathvista", "MathVista"), ("mathvision", "MathVision"), ("docvqa", "DocVQA"),
         ("chartqa", "ChartQA"), ("pathvqa", "PathVQA"), ("textvqa", "TextVQA"), ("vqa_rad", "VQA_RAD"), ("vqa-rad", "VQA_RAD"))


def canon(label):
    f0 = label.split(":")[0]
    low = f0.lower()
    for key, name in CANON:
        if key in low:
            return name
    return f0


RATIO = 0.2   # a match counts only if the thumbnail difference is at most this share of the eval image's own contrast
BLANK = 0.5   # eval images with less contrast than this (blank pages, plain fills) match anything and are never counted


def band_of(f, sp):
    """sp = contrast of the eval image's thumbnail (mean absolute deviation from its mean), None if it has no thumbnail.

    Calibration (manifest.json has the document-page part): the same picture re-rendered or re-encoded differs by at most
    0.17 of its contrast (99th percentile 0.14); the closest different picture differs by at least 0.23 (1st percentile 0.27).
    """
    k, mad = f["kind"], f.get("mad", -1)
    if sp is not None and sp < BLANK:
        return "lowinfo"
    if k == "md5":
        return "exact"
    if k == "dhash":
        if mad < 0:
            return "unver"
        if mad > 6:
            return "dhash_only"
        if sp is not None and mad > RATIO * sp:
            return "lowinfo"
        return "near" if mad <= 1.5 else "prob"
    if k == "docthumb":
        if mad > 2.5:
            return None
        if sp is not None and mad > RATIO * sp:
            return "lowinfo"
        return "near" if mad <= 1.5 else "prob"
    return None


def main():
    t0 = time.time()
    z = np.load(LEAK / "eval_ref_v2.npz")
    Dl, Ml, Ll = z["dhash"].tolist(), z["md5"].tolist(), z["label"].tolist()
    T = np.load(LEAK / "eval_ref_v2_thumbs.npz")["thumb"]
    T = T.reshape(len(T), -1).astype(np.float32)
    contrast = np.abs(T - T.mean(axis=1, keepdims=True)).mean(axis=1)
    SP = [float(contrast[t]) if t >= 0 else None for t in z["thumb_idx"].tolist()]
    del T
    pair_refs = collections.defaultdict(list)
    split_refs = collections.defaultdict(set)
    for line in gzip.open(LEAK / "eval_ref_v2_items.jsonl.gz", "rt"):
        it = json.loads(line)
        fam, split = it["label"].split(":")[:2]
        pair_refs[(int(it["dhash"], 16), it["md5"])].append((fam, split, it["ref"]))
        split_refs[(fam, split)].add(it["ref"])
    EQ = json.load(gzip.open(LEAK / "eval_item_questions.json.gz", "rt"))
    eq_items = collections.defaultdict(set)
    for ents in EQ.values():
        for fam, split, item, _ in ents:
            eq_items[(fam, split)].add(item)
    manifest = json.loads((LEAK / "manifest.json").read_text())
    items_total = {(p["family"], p["split"]): p.get("items") for p in manifest["benchmarks"]}
    valid_q = {k[:120] for k in json.loads((LEAK / "eval_questions_v2.json").read_text())}
    order = (V5 / "source_order.txt").read_text().split()
    tiers = json.loads((V5 / "source_tiers.json").read_text())
    tier_of = {s: t for t, ss in tiers.items() for s in ss}
    eval_hit = collections.defaultdict(lambda: collections.defaultdict(set))      # (fam, split) -> eval image ref -> sources
    items_leaked = collections.defaultdict(lambda: collections.defaultdict(set))  # (fam, split) -> eval item -> sources
    items_prob = collections.defaultdict(set)
    out = {}
    for src in order:
        rp = V5 / f"{src}.report.json"
        if not rp.exists():
            out[src] = {"status": "not_scanned", "tier": tier_of[src]}
            continue
        rep = json.loads(rp.read_text())
        ent = {k: rep.get(k) for k in ("status", "dataset_class", "rows_total", "rows_scanned", "rows_failed", "images_hashed",
                                        "unique_images", "partial_reason", "error", "failure_kinds", "failure_examples")}
        ent["tier"] = tier_of[src]
        rows = collections.defaultdict(set)
        pq = collections.defaultdict(set)
        dh_only = collections.defaultdict(set)
        lowinfo = set()
        qrows = collections.defaultdict(set)
        texts = {}
        imgflags = []
        fp = V5 / f"{src}.flags.jsonl.gz"
        try:
            if fp.exists():
                for line in gzip.open(fp, "rt"):
                    f = json.loads(line)
                    k = f["kind"]
                    if k == "rowtext":
                        texts[f["row"]] = [" " + t + " " for t in f["user"]]
                    elif k == "question":
                        if f["q"] in valid_q:
                            qrows[canon(f["label"])].add(f["row"])
                    else:
                        b = band_of(f, SP[f["ref"]])
                        if b == "dhash_only":
                            dh_only[canon(f["label"])].add(f["row"])
                        elif b == "lowinfo":
                            lowinfo.add(f["row"])
                        elif b:
                            imgflags.append((f["row"], f["ref"], b))
            for row, r, band in imgflags:
                pair = (Dl[r], Ml[r])
                prs = pair_refs.get(pair, ())
                memb = {(fam, split) for fam, split, _ in prs}
                if r < N_OLD and canon(Ll[r]) not in {m[0] for m in memb}:
                    memb.add((canon(Ll[r]), "old-list"))
                for fs in memb:
                    rows[fs + (band,)].add(row)
                if band in ("exact", "near"):
                    for fam, split, ref in prs:
                        eval_hit[(fam, split)][ref].add(src)
                if band != "unver":
                    ts = texts.get(row)
                    if ts:
                        for fam, split, item, nq in EQ.get(pair[1], ()):
                            if any((" " + nq + " ") in t for t in ts):
                                if band == "prob":
                                    pq[(fam, split, "prob")].add(row)
                                    items_prob[(fam, split)].add(item)
                                else:
                                    pq[(fam, split, "strict")].add(row)
                                    items_leaked[(fam, split)][item].add(src)
        except Exception as e:
            ent["summary_error"] = f"{type(e).__name__}: {str(e)[:300]} | {traceback.format_exc(limit=2)[-300:]}"
        splits = {}
        any_image, any_iq, any_prob = set(), set(), set()
        fam_rows = collections.defaultdict(set)
        for fs in sorted({k[:2] for k in rows}):
            exact = rows.get(fs + ("exact",), set())
            near = rows.get(fs + ("near",), set()) - exact
            image = exact | near
            iq = pq.get(fs + ("strict",), set()) & image
            prob = rows.get(fs + ("prob",), set()) - image
            probq = pq.get(fs + ("prob",), set()) - image
            unver = rows.get(fs + ("unver",), set()) - image
            has_q = fs[0] not in FIXED_PROMPT and fs[1] != "old-list" and bool(eq_items.get(fs))
            splits[f"{fs[0]}:{fs[1]}"] = {"exact": len(exact), "near": len(near), "image": len(image),
                                          "image_and_question": len(iq) if has_q else None,
                                          "image_other_question": len(image) - len(iq) if has_q else None,
                                          "probable": len(prob), "probable_and_question": len(probq) if has_q else None,
                                          "dhash_unverified": len(unver)}
            any_image |= image
            any_iq |= iq
            any_prob |= prob
            fam_rows[fs[0]] |= image
        ent["splits"] = splits
        ent["rows_sharing_an_eval_image"] = len(any_image)
        ent["rows_sharing_image_and_question"] = len(any_iq)
        ent["rows_probable"] = len(any_prob - any_image)
        ent["question_only_rows"] = {f: len(v - fam_rows.get(f, set())) for f, v in sorted(qrows.items()) if v - fam_rows.get(f, set())}
        ent["rows_matching_only_blank_or_low_contrast_eval_images"] = len(lowinfo - any_image - any_prob)
        ent["dhash_only_false_alarm_rows"] = len(set().union(*dh_only.values()) - any_image - any_prob) if dh_only else 0
        if any_image or any_prob:
            (V5 / f"{src}.flagged_rows.json").write_text(json.dumps({
                "source": src, "row_index": "index into the dataset the v5 config builds for this source",
                "rows_sharing_an_eval_image": sorted(any_image), "rows_sharing_image_and_question": sorted(any_iq),
                "rows_by_benchmark": {f: sorted(v) for f, v in sorted(fam_rows.items()) if v}, "probable_rows": sorted(any_prob - any_image)}))
        out[src] = ent

    def totals(fs):
        key = f"{fs[0]}:{fs[1]}"
        per = [(s, e["splits"][key]) for s, e in out.items() if key in e.get("splits", {})]
        img = sum(d["image"] for _, d in per)
        has_q = any(d["image_and_question"] is not None for _, d in per) or (fs[0] not in FIXED_PROMPT and bool(eq_items.get(fs)))
        iq = sum(d["image_and_question"] or 0 for _, d in per) if has_q else None
        top = sorted(((s, d["image"], d["image_and_question"]) for s, d in per if d["image"]), key=lambda x: -x[1])[:3]
        d = {"training_rows_sharing_an_image": img, "exact": sum(d["exact"] for _, d in per), "near": sum(d["near"] for _, d in per),
             "training_rows_sharing_image_and_question": iq, "probable_rows": sum(d["probable"] for _, d in per),
             "top_sources": top, "eval_images": len(split_refs.get(fs, ())), "eval_images_in_training": len(eval_hit.get(fs, {})),
             "eval_items": items_total.get(fs), "eval_items_with_image_and_question_in_training": len(items_leaked.get(fs, {})) if has_q else None,
             "eval_items_probable_extra": len(items_prob.get(fs, set()) - set(items_leaked.get(fs, {}))) if has_q else None}
        if fs[0] == "AI2D":
            strip = lambda x: x.replace("_transparent", "")
            leaked = {strip(i) for i in items_leaked.get(fs, {})}
            d["eval_items_counting_all_renderings"] = sum(1 for i in eq_items.get(fs, ()) if strip(i) in leaked)
        return d

    suite = {name: dict(family=fam, split=split, **totals((fam, split))) for name, fam, split in SUITE}
    suite_keys = {(fam, split) for _, fam, split in SUITE}
    other_keys = sorted({tuple(k.split(":", 1)) for e in out.values() for k, d in e.get("splits", {}).items() if d["image"] or d["probable"]} - suite_keys)
    other = {f"{a}:{b}": totals((a, b)) for a, b in other_keys}
    done = [s for s in order if out[s].get("status") in ("ok", "partial")]
    result = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sources_scanned": len(done), "sources_total": len(order),
              "suite": suite, "other_benchmarks_and_splits": other, "sources": out}
    (V5 / "summary.json").write_text(json.dumps(result, indent=1))
    # Which eval items have a training row with the same image and the same question, and through which sources.
    (V5 / "leaked_items.json").write_text(json.dumps(
        {f"{fam}:{split}": {item: sorted(srcs) for item, srcs in sorted(items.items())}
         for (fam, split), items in sorted(items_leaked.items())}, indent=0))

    def tops(t):
        return ", ".join(f"{s} {n}" + (f" ({q} same question)" if q else "") for s, n, q in t["top_sources"]) or "-"

    def qcell(v):
        return "n/a (one fixed prompt)" if v is None else str(v)

    rows_scanned = sum(out[s].get("rows_scanned") or 0 for s in done)
    rows_total = sum(out[s].get("rows_total") or 0 for s in done)
    L = [f"# v5 training data against eval_ref_v2 ({len(done)} of {len(order)} sources scanned, {rows_scanned:,} of {rows_total:,} rows; {result['generated']})", "",
         "## Totals for the 18-benchmark suite plus Dense Caption (the split we score)", "",
         "Training rows are summed over sources. \"Same question\" means the row has the eval image and a question the eval asks on it "
         "(the serious case); the remainder share only the image.", "",
         "| benchmark (split) | training rows sharing an image | of them, same question | three largest sources (rows) | eval images also in training | eval items with image and question in training |",
         "|---|---|---|---|---|---|"]
    for name, fam, split in SUITE:
        t = suite[name]
        items = qcell(t["eval_items_with_image_and_question_in_training"])
        if t["eval_items_with_image_and_question_in_training"] is not None:
            items += f" of {t['eval_items']}"
            if "eval_items_counting_all_renderings" in t:
                items += f" ({t['eval_items_counting_all_renderings']} counting both renderings of a question)"
        L.append(f"| {name} ({split}) | {t['training_rows_sharing_an_image']} ({t['exact']} exact + {t['near']} near) | {qcell(t['training_rows_sharing_image_and_question'])} | "
                 f"{tops(t)} | {t['eval_images_in_training']} of {t['eval_images']} | {items} |")
    L += ["", "## Other splits and benchmarks in the list", "",
          "| benchmark:split | training rows sharing an image | of them, same question | three largest sources (rows) | eval images also in training |", "|---|---|---|---|---|"]
    for k, t in other.items():
        if t["training_rows_sharing_an_image"]:
            L.append(f"| {k} | {t['training_rows_sharing_an_image']} ({t['exact']} exact + {t['near']} near) | {qcell(t['training_rows_sharing_image_and_question']) if not k.endswith(':old-list') else 'not compared'} | {tops(t)} | "
                     + (f"{t['eval_images_in_training']} of {t['eval_images']}" if t["eval_images"] else "-") + " |")
    L += ["", "## Every source", "",
          "Matches are `benchmark:split exact / verified near-duplicate / same question` in training rows; `*` marks a split the suite scores; "
          "`-` in the third place means the benchmark has one fixed prompt or its questions were not compared.", "",
          "| # | source | rows scanned / total | rows failed | rows sharing an eval image | matches |", "|---|---|---|---|---|---|"]
    for i, s in enumerate(order, 1):
        e = out[s]
        if e.get("status") not in ("ok", "partial"):
            L.append(f"| {i} | {s} | {e.get('status')} | - | - | - |")
            continue
        cells = []
        for k, d in sorted(e["splits"].items(), key=lambda kv: (tuple(kv[0].split(":", 1)) not in suite_keys, -kv[1]["image"])):
            if d["image"]:
                star = "*" if tuple(k.split(":", 1)) in suite_keys else ""
                cells.append(f"{k}{star} {d['exact']}/{d['near']}/{'-' if d['image_and_question'] is None else d['image_and_question']}")
        part = "" if e["status"] == "ok" else " (partial)"
        L.append(f"| {i} | {s} | {e['rows_scanned']} / {e['rows_total']}{part} | {e['rows_failed']} | {e['rows_sharing_an_eval_image']} | {'; '.join(cells) or 'none'} |")
    L += ["", "## Not readable, failed, partial, or with failed rows", ""]
    n_bad = 0
    for s in order:
        e = out[s]
        if e.get("status") != "ok" or e.get("rows_failed") or e.get("summary_error"):
            n_bad += 1
            ex = (e.get("failure_examples") or [["", ""]])[0][1] if e.get("rows_failed") else ""
            L.append(f"- {s}: status {e.get('status')}; rows {e.get('rows_scanned')}/{e.get('rows_total')}; rows failed {e.get('rows_failed')}; "
                     f"{e.get('partial_reason') or e.get('error') or ''} {json.dumps(e.get('failure_kinds') or {})} {str(ex)[:160]} {e.get('summary_error') or ''}".rstrip())
    if not n_bad:
        L.append("None.")
    L += ["", "## Notes", "",
          "- Row = one example of the dataset the v5 config builds for the source; a multi-image row counts once per benchmark split.",
          "- A partial source was stopped at its time limit; its rows were scanned in a seeded random order, so the scanned part is a uniform sample.",
          "- Near-duplicates against old-list entries that were not re-hashed here (no thumbnail) cannot be verified; they are `dhash_unverified` in summary.json.",
          "- A match counts only if the thumbnail difference is at most 0.2 of the eval image's own contrast, and never against a blank eval image; "
          "without this, blank pages and plain fills match thousands of rows (those rows are counted in summary.json as rows_matching_only_blank_or_low_contrast_eval_images).",
          "- For MMIU, BLINK and MuirBench the question is often a task template, so \"same question\" there is weaker than for the single-image benchmarks.",
          "- dHash-only false alarms (thumbnail difference above 6), probable matches and question-only matches are in summary.json, not in these tables.",
          "- Row lists for removal: v5/<source>.flagged_rows.json."]
    (V5 / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(f"sources done {len(done)}/{len(order)} in {time.time() - t0:.0f}s; wrote {V5 / 'summary.json'} and {V5 / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
