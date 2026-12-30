#!/usr/bin/env python3
"""Per-question pairing of two runs' vision evals: seed-pair margins (H321) and bundle reads (H322 to H326).

  pair_margins.py fetch JOBS...            download metrics.json and predictions of every finished job into the cache
  pair_margins.py check JOBS               per read: questions, reported score, the score rebuilt from per-question values
  pair_margins.py pair  A_JOBS B_JOBS      per read: A, B, B-A, paired 95% half-width W, F=|B-A|, m=max(F,W)
                        [--json OUT]       also write the table as JSON
                        [--captions-a FILE] [--captions-b FILE]   re-judged captions, when not at the default place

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
                     `pair` uses the settings both runs have (v5's reasoning read has the vision setting only).
  olmOCR-Bench       NOT rebuilt exactly: the reported overall is the mean of 8 test-weighted pass rates (7 document
                     categories and the baseline test), and the per-test outcomes are not saved. W is the stratified
                     half-width of the per-page pass fraction over the 7 categories. Marked `~`.
  Dense caption      the judge inside the eval calls a retired model, so every job scores 0. The read comes from the
                     re-judged captions (scripts/rejudge_caption.sh, gpt-4o-2024-08-06): the mean of recall and
                     consistency, per caption. Found at evals/caption_rejudge/<model tag>/out/<model tag>.captions.jsonl,
                     or named with --captions-a / --captions-b.
  Text cells         a quick look only. JOBS may be the text track's records (launched_<key>.tsv,agentic_<key>.tsv).
                     A task with a single metric and no primary metric uses that metric (RULER+); cells named
                     <x>-r<k> with the same task are repeats (SWE-bench Verified r0-r3): per instance the mean over
                     the repeats. TB Lite saves no per-task file here, so it gets no half-width. The text bands are
                     unweighted means of their tasks. The REGISTERED text margins come from the ledger's records and
                     its estimator (experiments/h295/estimator.py, experiments/h300/pooled_floor.py), not from here.
  OmniDocBench       NOT rebuilt exactly: the reported overall (0-100) is the mean of three parts over different page
                     elements ((1 - text edit) x 100, table TEDS, formula CDM). W is the half-width of the per-page
                     overall. Marked `~`.
Scoring errors: a job can finish with exit 0 while its scorer failed (a judge or extractor model that the provider
has retired: Dense Caption's gpt-4o-2024-05-13, the default MathVista task's gpt-4-0613). Each affected answer carries
`scoring_errors` and counts 0. A read says how many of its answers have one; above 1% it is not a score and gets no
margin (MAX_SCORING_ERRORS).
A read whose rebuilt score differs from the reported one is marked `~` and says so; F always uses the reported scores.
A benchmark that several jobs of a run report (MMMU reasoning at 16K and at 32K new tokens): `check` shows the last
job's; `pair` uses the last job tag that both runs have, and says so when the two runs' tags differ.
W = 1.96 * sd(d) / sqrt(n) over the questions both runs answered (paired on native_id), d = B - A per question.
A mean of benchmarks: F from the means, W = sqrt(sum of W_b^2) / k (benchmarks independent of each other).
"""
import collections, glob, json, math, os, re, subprocess, sys

CACHE = os.environ.get("EVAL_CACHE", "/weka/oe-training-default/jasonr/v8-new-data/evals/cache")
GROUPS = {  # experiments/v8-new-data/DESIGN.md
    "Documents": ["doc_qa", "info_qa", "chart_qa", "text_vqa"],
    "General": ["vqa2", "ai2d", "real_world_qa"],
    "Reasoning and multi-image": ["mmmu", "mmmu_pro", "muir_bench", "mmiu", "blink"],
    "Counting and pointing": ["countbench_qa", "pixmo_count", "pixmo_points_eval_mp", "sa_co_gold_point_4k_mp"],
    "OCR": ["olmocr_bench", "cc_ocr_multi_scene_en"],
}
SUITE18 = [t for g in GROUPS.values() for t in g]
TEXT_BANDS = [  # (name, regex on the task name); quick-look bands of the text cells
    ("MMLU", r"^mmlu_"), ("BFCL", r"^bfcl_"), ("HMMT (3 sets, unweighted)", r"^hmmt_"), ("AIME 2022-2024", r"^aime_20(22|23|24)"),
    ("RULER+ 64K", r"^ruler_plus_.*__65536$"), ("RULER+ 128K", r"^ruler_plus_.*__131072:hillclimb$"),
    ("RULER+ 256K", r"^ruler_plus_.*__262144:hillclimb$"), ("chat RULER+ 64K", r"^ruler_plus_.*__65536:hillclimb:chat"),
]
STRATIFIED = {"cc_ocr_multi_scene_en": ("cc_ocr", "cc_ocr", True), "olmocr_bench": ("olmocr_bench", "olmocr_bench", False)}  # item key a, b, exact?
MMMU_PRO = {"mmmu_pro", "mmmu_pro_cot"}


def jobs(spec):
    """-> [(job tag, experiment id)]. Two line formats: the vision launchers' `<model tag> <tag> <id> rc=0 ...` and the
    text track's records `<time>\t<cell name>\t<id>` (tag = the cell name after "textguard-"; a later line with the
    same cell name replaces an earlier one, which is how a rerun of a failed cell is recorded)."""
    out, text = [], {}
    for path in spec.split(","):
        for line in open(path):
            p = line.split()
            t = line.rstrip("\n").split("\t")
            if len(t) == 3 and t[2].startswith("01") and len(t[2]) == 26:
                text[t[1].split("textguard-")[-1]] = t[2]
            elif len(p) >= 4 and not line.startswith("#") and p[2].startswith("01") and p[3] == "rc=0":
                out.append((p[1], p[2]))
    return out + list(text.items())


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


REJUDGE = os.environ.get("CAPTION_REJUDGE", "/weka/oe-training-default/jasonr/v8-new-data/evals/caption_rejudge")


def model_tag(spec):
    for line in open(spec.split(",")[0]):
        p = line.split()
        if len(p) >= 4 and not line.startswith("#") and p[2].startswith("01"):
            return p[0]


def captions(path):
    """Re-judged captions -> the dense_caption read: per caption (recall + consistency) / 2."""
    rows = [json.loads(line) for line in open(path)]
    rv = [r["recall"] for r in rows if r.get("recall_valid")]
    cv = [r["consistency"] for r in rows if r.get("consistency_valid")]
    both = {str(r["native_id"]): 0.5 * (r["recall"] + r["consistency"]) for r in rows if r.get("recall_valid") and r.get("consistency_valid")}
    reported = 0.5 * (mean(rv) + mean(cv)) if rv and cv else float("nan")
    rebuilt = mean(list(both.values())) if both else float("nan")
    notes = ["re-judged with gpt-4o-2024-08-06"]
    if len(both) < len(rows):
        notes.append(f"{len(rows) - len(both)} of {len(rows)} captions lack a valid recall or consistency")
    exact = bool(both) and abs(rebuilt - reported) < 1e-6
    if not exact:
        notes.append(f"rebuilt {100*rebuilt:.2f} != reported")
    return dict(reported=reported, rebuilt=rebuilt, values=both, strata=None, exact=exact, notes=notes, src="rejudge")


def read_jobs(spec):
    """-> {task: [(job tag, experiment id, task meta, rows)]} in jobs-file order, for the jobs in the cache."""
    recs = collections.defaultdict(list)
    for tag, eid in jobs(spec):
        mf = metrics_file(eid)
        if not mf:
            continue
        m = json.load(open(mf))
        preds = glob.glob(os.path.dirname(mf) + "/predictions/*/*-predictions.jsonl")
        for t in m.get("tasks", []):
            pf = [p for p in preds if os.path.basename(p).rsplit("_", 1)[0] == t["task"].replace(":", "_")]
            rows = [json.loads(line) for p in pf for line in open(p)]
            recs[t["task"]].append((tag, eid, t, rows))
    return recs


MAX_SCORING_ERRORS = 0.01
PERCENT = {"omnidocbench_en"}      # tasks whose reported score is on 0-100; everything here is kept on 0-1


def scoring_errors(rows):
    return sum(1 for r in rows if any((o or {}).get("scoring_errors") for o in (r.get("model_output") or [])))


def primary(t):
    """(a, b) of a task's primary metric; a task without one that reports a single number uses that (RULER+);
    TB Lite's read is pass@1 (passed trials over trials), as the text table uses."""
    if t["task"].startswith("openthoughts_tblite") and "pass@1" in t["metrics"]:
        return "pass@1", "external"
    if "primary_metric" in t:
        a, _, b = t["primary_metric"].partition(":")
        return a, b
    leaves = [(a, b) for a, m in t["metrics"].items() for b in (m if isinstance(m, dict) else [""])]
    if len(leaves) != 1:
        raise SystemExit(f"{t['task']}: no primary metric and {len(leaves)} metrics")
    return leaves[0]


PRO_SETTINGS = ("standard_10_accuracy", "vision_accuracy")


def pro_settings(rs):
    """MMMU-Pro: {setting: ({question: outcome}, reported accuracy, job tag, {question: label})}; a later job replaces an earlier one's setting."""
    sets = {}
    for tag, eid, t, rows in rs:
        ids = [int(str(r["native_id"]).split("_")[-1]) for r in rows]
        inter = len(rows) > 1730        # the suite job interleaves the three settings: ids 3q, 3q+1, 3q+2
        for s in PRO_SETTINGS:
            v = {(i // 3 if inter else i): item(r, s, "mmmu_pro") for i, r in zip(ids, rows) if s in (r.get("instance_metrics") or {})}
            v = {q: x for q, x in v.items() if x is not None}
            if v:
                lab = {(i // 3 if inter else i): str(r.get("label")) for i, r in zip(ids, rows) if s in (r.get("instance_metrics") or {})}
                sets[s] = (v, t["metrics"][s]["mmmu_pro"], tag, lab)
    return sets


def choices(recs):
    """What a run offers per read: {task: job tags in order} and, for MMMU-Pro, {task: settings}."""
    return ({k: [r[0] for r in rs] for k, rs in recs.items() if k not in MMMU_PRO},
            {k: sorted(pro_settings(rs)) for k, rs in recs.items() if k in MMMU_PRO})


def build(recs, spec, caption_file=None, use_tag=None, use_settings=None):
    """-> {read: {"reported", "values": {id: value}, "strata": {id: stratum} | None, "exact", "notes": [..], "src"}}

    use_tag {task: job tag} picks the job of a benchmark that several jobs report (default: the last one);
    use_settings {task: [settings]} restricts MMMU-Pro to these settings (default: all the run has)."""
    use_tag, use_settings = use_tag or {}, use_settings or {}
    out = {}
    for task, rs in recs.items():
        notes = []
        if task in MMMU_PRO:
            sets = pro_settings(rs)
            use = [s for s in use_settings.get(task, PRO_SETTINGS) if s in sets]
            if len(use) == 2:
                a, b = sets[use[0]][0], sets[use[1]][0]
                values = {str(q): 0.5 * (a[q] + b[q]) for q in set(a) & set(b)}
                reported = 0.5 * (sets[use[0]][1] + sets[use[1]][1])
                la, lb = sets[use[0]][3], sets[use[1]][3]       # the same question has the same answer in both settings
                off = sum(la.get(q) != lb.get(q) for q in set(a) & set(b))
                if off or len(values) < max(len(a), len(b)):
                    notes.append(f"settings not matched per question ({off} of {len(values)} answers differ, {max(len(a), len(b)) - len(values)} unmatched): W is approximate")
            elif use:
                values = {str(q): x for q, x in sets[use[0]][0].items()}
                reported = sets[use[0]][1]
                notes.append(f"{use[0].replace('_accuracy', '').replace('_', '-')} setting only")
            else:
                values, reported = {}, float("nan")
                notes.append("no setting to use")
            rebuilt, strata = (mean(list(values.values())) if values else float("nan")), None
            src = "+".join(sorted({sets[s][2] for s in use}))
        else:
            reps = [r for r in rs if re.search(r"-r\d+$", r[0])]
            pick = [r for r in rs if r[0] == use_tag.get(task)] or rs
            tag, eid, t, rows = pick[-1]
            src = tag
            pa, pb = primary(t)
            reported = t["metrics"][pa][pb] if pb else t["metrics"][pa]
            if task in PERCENT:
                reported /= 100.0
            if len(reps) > 1 and len(reps) == len(rs):      # repeats of one cell: per instance the mean over the repeats
                per = collections.defaultdict(list)
                for _, _, tr, rr in reps:
                    for r in rr:
                        v = item(r, *(("resolved", pb) if pa == "resolve_rate" else (pa, pb)))
                        if v is not None:
                            per[str(r["native_id"])].append(v)
                values = {k: mean(v) for k, v in per.items() if len(v) == len(reps)}
                reported = mean([tr["metrics"][pa][pb] if pb else tr["metrics"][pa] for _, _, tr, _ in reps])
                rebuilt = mean(list(values.values())) if values else float("nan")
                notes.append(f"mean of {len(reps)} repeats")
                if len(values) < len(per):
                    notes.append(f"{len(per) - len(values)} instances not in every repeat")
                exact = bool(values) and abs(rebuilt - reported) < 1e-6
                if not exact:
                    notes.append(f"rebuilt {100*rebuilt:.2f} != reported")
                out[task] = dict(reported=float(reported), rebuilt=rebuilt, values=values, strata=None, exact=exact, notes=notes,
                                 src="+".join(r[0] for r in reps))
                continue
            if len(rs) > 1:
                notes.append(f"in {len(rs)} jobs ({', '.join(r[0] for r in rs)}); {tag} is used")
            if task in STRATIFIED:
                a, b, _ = STRATIFIED[task]
                values = {str(r["native_id"]): item(r, a, b) for r in rows}
                values = {k: v for k, v in values.items() if v is not None}
                strata = {k: k.split("/")[0] for k in values}
                by = collections.defaultdict(list)
                for k, v in values.items():
                    by[strata[k]].append(v)
                rebuilt = mean([mean(v) for v in by.values()]) if by else float("nan")
            else:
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
        used = [r for r in rs if r[0] in src.split("+")] or rs
        n_all = sum(len(r[3]) for r in used); n_err = sum(scoring_errors(r[3]) for r in used)
        if n_err:
            bad = n_err > MAX_SCORING_ERRORS * n_all
            notes.insert(0, f"{n_err} of {n_all} answers had a scoring error" + (": NOT A SCORE" if bad else ""))
            if bad:
                values, exact = {}, False
        out[task] = dict(reported=float(reported), rebuilt=rebuilt, values=values, strata=strata, exact=exact, notes=notes, src=src)
    tag = model_tag(spec)
    cf = caption_file or (f"{REJUDGE}/{tag}/out/{tag}.captions.jsonl" if tag else None)
    if cf and os.path.exists(cf):
        out["dense_caption"] = captions(cf)
    elif "dense_caption" in out:    # the judge inside the eval is retired: its 0 is not a score
        out["dense_caption"] = dict(reported=float("nan"), rebuilt=float("nan"), values={}, strata=None, exact=False, src="caption",
                                    notes=["not re-judged yet: the eval's own judge model is retired and scores 0 (rejudge_caption.sh)"])
    return out


def load(spec, caption_file=None):
    return build(read_jobs(spec), spec, caption_file)


def load_pair(spec_a, spec_b, cap_a=None, cap_b=None):
    """Both runs, each read taken from the same job tag and the same MMMU-Pro settings where both runs have them."""
    ra, rb = read_jobs(spec_a), read_jobs(spec_b)
    (ta, sa), (tb, sb) = choices(ra), choices(rb)
    use_tag, use_set, extra = {}, {}, collections.defaultdict(list)
    for k in set(ta) & set(tb):
        common = [t for t in tb[k] if t in ta[k]]
        if common:
            use_tag[k] = common[-1]
        elif ta[k][-1] != tb[k][-1]:
            extra[k].append(f"job tags differ: A {ta[k][-1]}, B {tb[k][-1]}")
    for k in set(sa) & set(sb):
        use_set[k] = [s for s in PRO_SETTINGS if s in sa[k] and s in sb[k]]
        only = [(n, s) for n, x, y in (("A", sa[k], sb[k]), ("B", sb[k], sa[k])) for s in x if s not in y]
        if only:
            extra[k].append("left out: " + ", ".join(f"{s.replace('_accuracy', '').replace('_', '-')} (only {n} has it)" for n, s in only))
    A, B = build(ra, spec_a, cap_a, use_tag, use_set), build(rb, spec_b, cap_b, use_tag, use_set)
    for k, notes in extra.items():
        for T in (A, B):
            if k in T:
                T[k]["notes"] = T[k]["notes"] + notes
    return A, B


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


def opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def main():
    cmd = sys.argv[1]
    if cmd == "fetch":
        for spec in sys.argv[2:]:
            for tag, eid in jobs(spec):
                print(f"{tag:22s} {eid} {fetch_one(eid)}", flush=True)
    elif cmd == "check":
        T = load(sys.argv[2], opt("--captions-a"))
        print(f"{'read':26s} {'from':20s} {'questions':>9s} {'reported':>9s} {'rebuilt':>9s}  notes")
        for k, t in sorted(T.items()):
            print(f"{k:26s} {t['src'][:20]:20s} {len(t['values']):9d} {100*t['reported']:9.3f} {100*t['rebuilt']:9.3f}  "
                  + ("" if t["exact"] else "~ ") + "; ".join(t["notes"]))
    elif cmd == "pair":
        A, B = load_pair(sys.argv[2], sys.argv[3], opt("--captions-a"), opt("--captions-b"))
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
            if f != f or w != w:     # a read that one run lacks gets no margin
                print(f"{k:26s} {n:6d} {100*ra:7.2f} {100*rb:7.2f} {'-':>7s} {'-':>6s} {'-':>6s} {'-':>6s}  no margin: {'; '.join(notes)}")
                table.append(dict(read=k, n=n, a=ra, b=rb, diff=None, w=None, f=None, m=None, exact=False, notes=notes))
                continue
            rows[k] = dict(a=ra, b=rb, w=w, n=n, exact=exact)
            table.append(dict(read=k, n=n, a=ra, b=rb, diff=rb - ra, w=w, f=f, m=max(f, w), exact=exact, notes=notes))
            print(f"{k:26s} {n:6d} {100*ra:7.2f} {100*rb:7.2f} {100*(rb-ra):+7.2f} {'' if exact else '~'}{100*w:5.2f} {100*f:6.2f} {100*max(f,w):6.2f}  {'; '.join(notes)}")
        names = sorted(set(A) | set(B))
        bands = [(g, [t for t in names if re.search(rx, t)]) for g, rx in TEXT_BANDS]
        vision = [(g, ts) for g, ts in list(GROUPS.items()) + [("18-benchmark mean", SUITE18)] if any(t in names for t in ts)]
        for g, ts in vision + [(g, ts) for g, ts in bands if ts]:
            if not all(t in rows for t in ts):
                miss = [t for t in ts if t not in rows]
                print(f"{g:26s} {'-':>6s}   incomplete: {miss if len(miss) <= 4 else str(len(miss)) + ' of ' + str(len(ts)) + ' tasks'}")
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
