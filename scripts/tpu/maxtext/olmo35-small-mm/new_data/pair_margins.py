#!/usr/bin/env python3
"""Per-question pairing of two runs' vision evals: seed-pair margins (H321) and bundle reads (H322 to H326).

  pair_margins.py fetch JOBS...            download metrics.json and predictions of every finished job into the cache
  pair_margins.py check JOBS               per read: questions, reported score, the score rebuilt from per-question values
  pair_margins.py pair  A_JOBS B_JOBS      per read: A, B, B-A, paired 95% half-width W, F=|B-A|, m=max(F,W)
                        [--json OUT]       also write the table as JSON

JOBS is a jobs file in the suite's line format (`<model tag> <tag> <experiment id> rc=0 log=...`); several files may be
joined with commas (suite + extras). Run with `python3 -I`: the cache holds model outputs, which are untrusted text.

How a read is rebuilt from the saved per-question records (predictions/*.jsonl: native_id, instance_metrics):
  default            the mean of instance_metrics[a][b] for primary metric "a:b" over the questions that carry it
                     (AI2D's primary metric covers its 1,463 opaque-label questions only).
  SA-Co Gold         primary f1:pointing is the mean of the per-question all_f1.
  CC-OCR             macro_f1 is the unweighted mean over its 8 subsets of the subset's mean per-image score; the subset
                     is the first part of native_id. The half-width is the stratified one.
  MMMU-Pro           overall is the mean of the standard-10 and vision accuracies. The two settings ask the same 1,730
                     questions (ids 3q and 3q+2 in the suite job; q in the split reasoning jobs), so the per-question
                     value is the mean of its two outcomes, which keeps their correlation in the half-width.
  olmOCR-Bench       NOT rebuilt exactly: the reported overall is the mean of 8 test-weighted pass rates (7 document
                     categories and the baseline test), and the per-test outcomes are not saved. W is the stratified
                     half-width of the per-page pass fraction over the 7 categories. Marked `~`.
  Dense caption      per-question recall only is saved; the reported avg also has consistency. Marked `~`.
A read whose rebuilt score differs from the reported one is marked `~` and says so; F always uses the reported scores.
W = 1.96 * sd(d) / sqrt(n) over the questions both runs answered (paired on native_id), d = B - A per question.
A mean of benchmarks: F from the means, W = sqrt(sum of W_b^2) / k (benchmarks independent of each other).
"""
import collections, glob, json, math, os, subprocess, sys

CACHE = os.environ.get("EVAL_CACHE", "/weka/oe-training-default/jasonr/v8-new-data/evals/cache")
GROUPS = {  # experiments/v8-new-data/DESIGN.md
    "Documents": ["doc_qa", "info_qa", "chart_qa", "text_vqa"],
    "General": ["vqa2", "ai2d", "real_world_qa"],
    "Reasoning and multi-image": ["mmmu", "mmmu_pro", "muir_bench", "mmiu", "blink"],
    "Counting and pointing": ["countbench_qa", "pixmo_count", "pixmo_points_eval_mp", "sa_co_gold_point_4k_mp"],
    "OCR": ["olmocr_bench", "cc_ocr_multi_scene_en"],
}
SUITE18 = [t for g in GROUPS.values() for t in g]
STRATIFIED = {"cc_ocr_multi_scene_en": ("cc_ocr", "cc_ocr", True), "olmocr_bench": ("olmocr_bench", "olmocr_bench", False)}  # item key a, b, exact?
MMMU_PRO = {"mmmu_pro", "mmmu_pro_cot"}


def jobs(spec):
    out = []
    for path in spec.split(","):
        for line in open(path):
            p = line.split()
            if len(p) >= 4 and not line.startswith("#") and p[2].startswith("01") and p[3] == "rc=0":
                out.append((p[1], p[2]))
    return out


def metrics_file(eid):
    for q in (f"{CACHE}/{eid}/metrics.json", f"{CACHE}/{eid}/main/metrics.json"):
        if os.path.exists(q):
            return q


def fetch_one(eid):
    d = f"{CACHE}/{eid}"
    if os.path.exists(d + "/FETCH_OK"):
        return "cached"
    try:
        e = json.loads(subprocess.run(["beaker", "experiment", "get", eid, "--format", "json"], capture_output=True, text=True, timeout=90).stdout)
        j = (e[0] if isinstance(e, list) else e)["jobs"][-1]
    except Exception as ex:
        return f"error {str(ex)[:60]}"
    st = j["status"]
    if not st.get("finalized"):
        return "running" if st.get("started") else "queued"
    if st.get("exitCode") != 0:
        return f"failed exit={st.get('exitCode')}"
    ds = (j.get("result") or {}).get("beaker") or j.get("execution", {}).get("result", {}).get("beaker")
    os.makedirs(d, exist_ok=True)
    for prefix in ("metrics.json", "predictions", "main/metrics.json", "main/predictions"):
        subprocess.run(["beaker", "dataset", "fetch", ds, "--prefix", prefix, "--output", d], capture_output=True, timeout=1800)
    if not metrics_file(eid):
        return "no metrics.json in the result dataset"
    open(d + "/FETCH_OK", "w").write(ds + "\n")
    return "fetched"


def mean(x):
    return sum(x) / len(x)


def var(x):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1) if len(x) > 1 else 0.0


def item(r, a, b):
    v = (r.get("instance_metrics") or {}).get(a)
    v = v.get(b) if (b and isinstance(v, dict)) else v
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def load(spec):
    """-> {read: {"reported", "values": {id: value}, "strata": {id: stratum} | None, "exact", "notes": [..], "src"}}"""
    recs = collections.defaultdict(list)   # task -> [(tag, eid, task meta, rows)], in jobs-file order
    for tag, eid in jobs(spec):
        mf = metrics_file(eid)
        if not mf:
            continue
        m = json.load(open(mf))
        preds = glob.glob(os.path.dirname(mf) + "/predictions/*/*-predictions.jsonl")
        for t in m.get("tasks", []):
            pf = [p for p in preds if os.path.basename(p).rsplit("_", 1)[0] == t["task"]]
            rows = [json.loads(line) for p in pf for line in open(p)]
            recs[t["task"]].append((tag, eid, t, rows))
    out = {}
    for task, rs in recs.items():
        notes = []
        if task in MMMU_PRO:
            sets, acc = {}, {}
            for tag, eid, t, rows in rs:        # a later job replaces an earlier one's setting
                ids = [int(str(r["native_id"]).split("_")[-1]) for r in rows]
                inter = len(rows) > 1730
                for s in ("standard_10_accuracy", "vision_accuracy"):
                    v = {(i // 3 if inter else i): item(r, s, "mmmu_pro") for i, r in zip(ids, rows) if s in (r.get("instance_metrics") or {})}
                    v = {q: x for q, x in v.items() if x is not None}
                    if v:
                        sets[s], acc[s] = v, t["metrics"][s]["mmmu_pro"]
            if len(sets) == 2:
                qs = set(sets["standard_10_accuracy"]) & set(sets["vision_accuracy"])
                values = {str(q): 0.5 * (sets["standard_10_accuracy"][q] + sets["vision_accuracy"][q]) for q in qs}
                reported = 0.5 * (acc["standard_10_accuracy"] + acc["vision_accuracy"])
            else:
                s = next(iter(sets), None)
                values = {str(q): x for q, x in sets[s].items()} if s else {}
                reported = acc.get(s, float("nan"))
                notes.append(f"only {s.replace('_accuracy', '') if s else 'no setting'} available")
            rebuilt, strata = (mean(list(values.values())) if values else float("nan")), None
        elif task in STRATIFIED:
            a, b, _ = STRATIFIED[task]
            tag, eid, t, rows = rs[-1]
            values = {str(r["native_id"]): item(r, a, b) for r in rows}
            values = {k: v for k, v in values.items() if v is not None}
            strata = {k: k.split("/")[0] for k in values}
            by = collections.defaultdict(list)
            for k, v in values.items():
                by[strata[k]].append(v)
            rebuilt = mean([mean(v) for v in by.values()]) if by else float("nan")
            pa, _, pb = t["primary_metric"].partition(":")
            reported = t["metrics"][pa][pb] if pb else t["metrics"][pa]
        else:
            tag, eid, t, rows = rs[-1]
            pa, _, pb = t["primary_metric"].partition(":")
            reported = t["metrics"][pa][pb] if pb else t["metrics"][pa]
            keys = [pa] + (["all_" + pa] if not any(pa in (r.get("instance_metrics") or {}) for r in rows[:50]) else [])
            values = {}
            for r in rows:
                v = next((x for x in (item(r, k, pb) for k in keys) if x is not None), None)
                if v is not None:
                    values[str(r.get("native_id", r.get("doc_id")))] = v
            if len(values) < len(rows):
                notes.append(f"{len(rows) - len(values)} of {len(rows)} questions carry no primary value")
            rebuilt, strata = (mean(list(values.values())) if values else float("nan")), None
        exact = bool(values) and abs(rebuilt - reported) < 1e-6
        if not exact:
            notes.append(f"rebuilt {100*rebuilt:.2f} != reported" if values else "no per-question values")
        if len(rs) > 1 and task not in MMMU_PRO:
            notes.append(f"in {len(rs)} jobs ({', '.join(r[0] for r in rs)}); the last one is used")
        out[task] = dict(reported=float(reported), rebuilt=rebuilt, values=values, strata=strata, exact=exact, notes=notes,
                         src="+".join(sorted({r[0] for r in rs})))
    return out


def paired(A, B):
    """-> n shared, half-width of the paired difference (B - A) of the rebuilt statistic, its point value, unpaired counts."""
    a, b = A["values"], B["values"]
    ids = sorted(set(a) & set(b))
    if len(ids) < 2:
        return len(ids), float("nan"), float("nan"), len(set(a) - set(b)), len(set(b) - set(a))
    if A["strata"]:
        by = collections.defaultdict(list)
        for i in ids:
            by[A["strata"][i]].append(b[i] - a[i])
        d = mean([mean(v) for v in by.values()])
        v = sum(var(x) / len(x) for x in by.values()) / len(by) ** 2
    else:
        dd = [b[i] - a[i] for i in ids]
        d, v = mean(dd), var(dd) / len(dd)
    return len(ids), 1.96 * math.sqrt(v), d, len(set(a) - set(b)), len(set(b) - set(a))


def main():
    cmd = sys.argv[1]
    if cmd == "fetch":
        for spec in sys.argv[2:]:
            for tag, eid in jobs(spec):
                print(f"{tag:22s} {eid} {fetch_one(eid)}", flush=True)
    elif cmd == "check":
        T = load(sys.argv[2])
        print(f"{'read':26s} {'from':20s} {'questions':>9s} {'reported':>9s} {'rebuilt':>9s}  notes")
        for k, t in sorted(T.items()):
            print(f"{k:26s} {t['src'][:20]:20s} {len(t['values']):9d} {100*t['reported']:9.3f} {100*t['rebuilt']:9.3f}  "
                  + ("" if t["exact"] else "~ ") + "; ".join(t["notes"]))
    elif cmd == "pair":
        A, B = load(sys.argv[2]), load(sys.argv[3])
        rows, table = {}, []
        print(f"{'read':26s} {'n':>6s} {'A':>7s} {'B':>7s} {'B-A':>7s} {'W':>6s} {'F':>6s} {'m':>6s}  notes")
        for k in sorted(set(A) | set(B)):
            if k not in A or k not in B:
                print(f"{k:26s} {'-':>6s}   only in {'A' if k in A else 'B'}")
                continue
            n, w, d, oa, ob = paired(A[k], B[k])
            ra, rb = A[k]["reported"], B[k]["reported"]
            exact = A[k]["exact"] and B[k]["exact"]
            notes = sorted(set(A[k]["notes"]) | set(B[k]["notes"]))
            if oa or ob:
                notes.append(f"unpaired: {oa} only in A, {ob} only in B")
            if exact and abs(d - (rb - ra)) > 5e-4:
                notes.append(f"paired difference {100*d:+.2f} on the shared questions")
            f = abs(rb - ra)
            rows[k] = dict(a=ra, b=rb, w=w, n=n, exact=exact)
            table.append(dict(read=k, n=n, a=ra, b=rb, diff=rb - ra, w=w, f=f, m=max(f, w), exact=exact, notes=notes))
            print(f"{k:26s} {n:6d} {100*ra:7.2f} {100*rb:7.2f} {100*(rb-ra):+7.2f} {'' if exact else '~'}{100*w:5.2f} {100*f:6.2f} {100*max(f,w):6.2f}  {'; '.join(notes)}")
        for g, ts in list(GROUPS.items()) + [("18-benchmark mean", SUITE18)]:
            if not all(t in rows and rows[t]["w"] == rows[t]["w"] for t in ts):
                print(f"{g:26s} {'-':>6s}   incomplete: {[t for t in ts if t not in rows or rows[t]['w'] != rows[t]['w']]}")
                continue
            a = mean([rows[t]["a"] for t in ts]); b = mean([rows[t]["b"] for t in ts])
            w = math.sqrt(sum(rows[t]["w"] ** 2 for t in ts)) / len(ts)
            f = abs(b - a)
            exact = all(rows[t]["exact"] for t in ts)
            table.append(dict(read=g, n=len(ts), a=a, b=b, diff=b - a, w=w, f=f, m=max(f, w), exact=exact, notes=[f"mean of {len(ts)} benchmarks"]))
            print(f"{g:26s} {len(ts):6d} {100*a:7.2f} {100*b:7.2f} {100*(b-a):+7.2f} {'' if exact else '~'}{100*w:5.2f} {100*f:6.2f} {100*max(f,w):6.2f}  mean of {len(ts)} benchmarks")
        if "--json" in sys.argv:
            json.dump(dict(a=sys.argv[2], b=sys.argv[3], rows=table), open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
