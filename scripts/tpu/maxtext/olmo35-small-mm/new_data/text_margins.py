#!/usr/bin/env python3
"""Margins of the text and agentic reads between two runs, in H321's form: m = max(F, W) per band.

usage, from a checkout of the post-training ledger (its parser and statistics do the work):
  cd LEDGER && uv run python /path/to/text_margins.py pair KEY_A KEY_B [--json OUT.json]

KEY is a run key of text_items_fetch.py, which must have fetched both runs' cells first (this tool reads its cache
and calls nothing).

  F  |B - A| of the band's value. The value is the one the text table (chain/tools/text.py) and H319's read use:
     each task's primary metric from metrics.json, and for a band of several tasks their unweighted mean
     (RULER+ by context length, MMLU's subjects, BFCL's categories, HMMT's contests, AIME's years).
  W  the paired 95% half-width on the band's questions, paired on native_id, by the ledger's registered estimator
     (experiments/h295/estimator.py): exact McNemar for single-draw 0/1 rows, paired Wald for fractional rows and
     for the per-question draw means of a multi-draw task, a bootstrap over PopQA's 16 templates. For a band of k
     tasks, 1.96 x sqrt(sum of the tasks' paired Wald SE^2) / k (tasks on disjoint questions).
  SWE-bench Verified and TB Lite: H319's rule (its chain/tools/agentic319.py, after H306's read_swe.py): the
     per-item mean over the finished draws, a paired percentile bootstrap over items (10,000, seed 0); the two
     SWE items H319 drops are dropped. TB Lite's value is the pass@1 that metrics.json and H319's table report:
     an attempt passes at reward 1 (partial credit is not a pass), and the item is the task (88 tasks, 2 attempts
     each; the results file gives the second attempt its own native_id, `<task>__1`).

  Three cells the ledger's parser refuses are read by this file's own reader, and flagged `own-reader`: BFCL live
     repeats one native_id (the repeats are numbered in file order), WildGuardTest scores only part of its rows
     (the unscored rows are left out), and MultiChallenge's primary metric is a macro average over its categories
     (read with the ledger's weighted paired Wald, equal weight per category).

A band is printed only if both runs hold all of its cells; a band missing on one side is listed as incomplete and
gets no margin. Flags: `agg` the reported value is not rebuilt from the per-question rows (so W is approximate),
`cov` the two runs do not share every question, `unrel` the normal approximation's check fails (under 30
effective independent questions, or under 2 draws a question), as in the ledger's estimator.
"""
import collections, glob, json, pathlib, re, sys

CACHE = "/weka/olmo-3p5-post-checkpoints/jasonr/v8nd/text_items/"
DROP = {"matplotlib__matplotlib-22871", "matplotlib__matplotlib-26208"}   # as H319's agentic read
H319_READS = {"HMMT", "RULER 64K", "RULER 128K", "RULER 256K", "ifeval", "BFCL", "livecodebench", "MMLU", "gpqa_main",
              "popqa", "omega_500", "omega_500_out", "harmbench", "xstest", "SWE-bench Verified", "TB Lite"}
Z = 1.959964

ROOT = pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
from ledger import results, stats  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("h295_estimator", ROOT / "experiments/h295/estimator.py")
estimator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(estimator)


def band_of(cell, task):
    m = re.search(r"rp(64|128|256)k", cell)
    if m:
        return ("chat " if cell.startswith("chat") else "") + f"RULER {m[1]}K"
    for prefix, name in (("mmlu", "MMLU"), ("bfcl", "BFCL")):
        if task.startswith(prefix):
            return name
    if "hmmt" in task:
        return "HMMT"
    if task.startswith("aime"):
        return "AIME(90)"
    return task.split(":")[0]


def draws_in(directory, task):
    stem = results.canonical_task(task)
    for f in sorted(glob.glob(str(directory / "predictions" / "**" / f"*{stem}*.jsonl"), recursive=True)):
        with open(f) as fh:
            row = json.loads(fh.readline())
        out = row.get("model_output")
        return len(out) if isinstance(out, list) else 1
    return 1


def own_reader(directory, task, metric):
    """(items, category of each item, unscored rows, repeated ids) for a file the ledger's parser refuses."""
    stem = results.canonical_task(task)
    paths = sorted(glob.glob(str(directory / "predictions" / "**" / f"*{stem}*.jsonl"), recursive=True))
    exact = re.compile(rf"^{re.escape(stem)}_[0-9a-f]+(-predictions)?\.jsonl$")
    paths = [p for p in paths if exact.match(pathlib.Path(p).name)] or paths
    name, _, scorer = metric.partition(":")
    items, groups, seen, unscored = {}, {}, collections.Counter(), 0
    for p in paths:
        for line in open(p):
            row = json.loads(line)
            im = row.get("instance_metrics") or {}
            if name not in im:
                unscored += 1
                continue
            v = im[name]
            if isinstance(v, dict):
                v = v[scorer] if scorer else next(iter(v.values()))
            nid = str(row["native_id"])
            seen[nid] += 1
            if seen[nid] > 1:
                nid = f"{nid}#{seen[nid]}"
            items[nid] = float(v)
            cats = [k for k in im if k.startswith(name + "_")]
            if len(cats) == 1:
                groups[nid] = cats[0]
    return items, groups, unscored, sum(c - 1 for c in seen.values() if c > 1)


def read_run(key):
    """{(cell, task): {agg, items {native_id: value}, draws}} over the dev cells fetched for key."""
    out, problems = {}, []
    for d in sorted(glob.glob(f"{CACHE}{key}-textguard-v2-*")):
        directory = pathlib.Path(d)
        cell = directory.name.split("-textguard-v2-")[1]
        if not (directory / ".fetched").exists():
            continue
        for t in json.load(open(directory / "metrics.json")).get("tasks", []):
            if not t.get("primary_metric"):   # RULER+ names none and reports one number: that number, as the text table
                leaves = [(k, s) for k, m in (t.get("metrics") or {}).items()
                          for s, v in (m.items() if isinstance(m, dict) else [("", m)]) if isinstance(v, (int, float))]
                if len(leaves) != 1:
                    continue
                t = dict(t, primary_metric=":".join(x for x in leaves[0] if x))
            name, _, scorer = t["primary_metric"].partition(":")
            v = t["metrics"][name]
            agg = v[scorer] if scorer else v
            entry = {"agg": float(agg), "items": {}, "groups": None, "own": "", "draws": draws_in(directory, t["task"])}
            try:
                if name == "macro_accuracy":
                    raise KeyError("a macro average has no per-question value")
                entry["items"] = {r["native_id"]: r["correct"] for r in results.parse_olmo_eval(directory, t["task"], t["primary_metric"])}
            except (KeyError, ValueError) as first:
                try:
                    metric = t["primary_metric"].replace("macro_accuracy", "accuracy")
                    items, groups, unscored, repeats = own_reader(directory, t["task"], metric)
                    entry["items"], entry["groups"] = items, (groups if name == "macro_accuracy" else None)
                    entry["own"] = f"{unscored} unscored rows, {repeats} repeated ids" + (", macro over categories" if entry["groups"] else "")
                    if entry["groups"] is not None and set(groups) != set(items):
                        raise ValueError("a row without exactly one category")
                except Exception as x:   # a cell nobody can read gets no interval, and says so
                    problems.append(f"{key} {cell} {t['task']}: {type(first).__name__}: {str(first)[:110]}; own reader: {type(x).__name__}: {str(x)[:80]}")
                    entry["items"] = {}
            out[(cell, t["task"])] = entry
    return out, problems


def rebuilt(side):
    """The reported value from the per-question rows: their mean, or the mean of the category means."""
    if side["groups"] is None:
        return sum(side["items"].values()) / len(side["items"])
    by = collections.defaultdict(list)
    for i, v in side["items"].items():
        by[side["groups"][i]].append(v)
    return sum(sum(v) / len(v) for v in by.values()) / len(by)


def member(task, a, b):
    ids = sorted(set(a["items"]) & set(b["items"]))
    if not ids:
        return None
    xa, xb = [a["items"][i] for i in ids], [b["items"][i] for i in ids]
    wald = stats.paired_wald(xa, xb, task)
    eff, flags = None, []
    if a["own"] or b["own"]:
        flags.append("own-reader")
    if a["groups"] is not None:
        cats = sorted(set(a["groups"].values()))
        wald = eff = stats.weighted_paired_wald(xa, xb, [a["groups"][i] for i in ids], {c: 1 / len(cats) for c in cats}, task)
    elif "popqa" in task:
        try:
            eff = stats.cluster_bootstrap(xa, xb, estimator.clusters_for(task, ids), task)
        except KeyError:
            flags.append("popqa-template-lookup-failed")
    if eff is None:
        eff = estimator.from_means(xa, xb, max(a["draws"], b["draws"]) > 1, task)
    if eff.reliable is False:
        flags.append("unrel")
    for side in (a, b):
        if abs(rebuilt(side) - side["agg"]) > 5e-4:
            flags.append("agg")
            break
    if len(ids) < max(len(a["items"]), len(b["items"])):
        flags.append("cov")
    d = [y - x for x, y in zip(xa, xb)]
    mean = sum(d) / len(d)
    return {"n": len(ids), "se": (wald.ci_high - wald.ci_low) / (2 * Z), "half": (eff.ci_high - eff.ci_low) / 2,
            "method": eff.method, "flags": flags, "centred": [(v - mean) / len(d) for v in d]}


def units(stat):
    """Effective independent questions behind a band's mean of task means (the estimator's check, on the band)."""
    sq = [(c / len(stat)) ** 2 for s in stat for c in s["centred"]]
    fourth = sum(v * v for v in sq)
    return sum(sq) ** 2 / fourth if fourth else 0.0


def agentic_items(path):
    d = json.load(open(path))
    rows = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
    out = {}
    for x in rows:
        m = x["instance_metrics"]
        k = next(q for q in ("resolved", "resolve_rate", "reward", "pass") if q in m)
        v = m[k]
        v = float((v.get("external") if isinstance(v, dict) else v) or 0)
        if k == "reward":   # TB Lite: the task is the item, and only a full reward is a pass
            out.setdefault(x.get("task_id") or re.sub(r"__\d+$", "", x["native_id"]), []).append(1.0 if v >= 1 - 1e-9 else 0.0)
        else:
            out.setdefault(x["native_id"], []).append(v)
    return out


def agentic(key):
    """{'SWE-bench Verified': ({id: [draws]}, n_draws), 'TB Lite': (...)} from the fetched result files."""
    out = {}
    swe, n = {}, 0
    for r in range(4):
        f = f"{CACHE}{key}-textguard-swev-r{r}/swe_bench_verified_results.json"
        if pathlib.Path(f).exists() and pathlib.Path(f).with_name(".fetched").exists():
            n += 1
            for k, v in agentic_items(f).items():
                swe.setdefault(k, []).extend(v)
    if n:
        out["SWE-bench Verified"] = (swe, n)
    f = f"{CACHE}{key}-textguard-tblite-d2/openthoughts_tblite_results.json"
    if pathlib.Path(f).exists():
        items = agentic_items(f)
        out["TB Lite"] = (items, max(len(v) for v in items.values()))
    return out


def boot(a, b, ids):
    import numpy as np
    d = np.array([sum(b[k]) / len(b[k]) - sum(a[k]) / len(a[k]) for k in ids])
    g = np.random.default_rng(0)
    means = d[g.integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    va = sum(sum(a[k]) / len(a[k]) for k in ids) / len(ids)
    vb = sum(sum(b[k]) / len(b[k]) for k in ids) / len(ids)
    return va, vb, float(hi - lo) / 2


def pair(key_a, key_b):
    A, pa = read_run(key_a)
    B, pb = read_run(key_b)
    bands = {}
    for (cell, task) in sorted(set(A) | set(B)):
        bands.setdefault(band_of(cell, task), []).append((cell, task))
    rows, incomplete = [], []
    for name, members in sorted(bands.items()):
        if any(m not in A or m not in B for m in members):
            incomplete.append((name, sum(m in A for m in members), sum(m in B for m in members), len(members)))
            continue
        va = sum(A[m]["agg"] for m in members) / len(members)
        vb = sum(B[m]["agg"] for m in members) / len(members)
        stat = [member(m[1], A[m], B[m]) for m in members]
        flags = sorted({f for s in stat if s for f in s["flags"]} | ({"no-items"} if any(s is None for s in stat) else set()))
        if any(s is None for s in stat):
            half, method = None, "-"
        elif len(stat) == 1:
            half, method = stat[0]["half"], stat[0]["method"]
        else:
            half, method = Z * sum(s["se"] ** 2 for s in stat) ** 0.5 / len(stat), f"paired-wald over {len(stat)} tasks"
            if max(A[m]["draws"] for m in members) > 1:   # the multi-draw check, on the band and not on each task
                flags = sorted((set(flags) - {"unrel"}) | ({"unrel"} if units(stat) < 30 - 1e-9 else set()))
        scale = 100.0 if max(abs(va), abs(vb)) <= 1.0 else 1.0
        rows.append({"band": name, "a": va * scale, "b": vb * scale, "F": abs(vb - va) * scale,
                     "W": None if half is None else half * scale, "tasks": len(members),
                     "items": sum(s["n"] for s in stat if s), "draws": max(A[m]["draws"] for m in members),
                     "method": method, "flags": flags, "h319_read": name in H319_READS})
    ga, gb = agentic(key_a), agentic(key_b)
    for name in ("SWE-bench Verified", "TB Lite"):
        if name not in ga or name not in gb:
            incomplete.append((name, int(name in ga), int(name in gb), 1))
            continue
        (a, na), (b, nb) = ga[name], gb[name]
        ids = [k for k in sorted(a) if k in b and k not in DROP]
        va, vb, half = boot(a, b, ids)
        flags = [] if (na == nb and (name != "SWE-bench Verified" or na == 4)) else [f"draws {na} vs {nb}"]
        rows.append({"band": name, "a": va * 100, "b": vb * 100, "F": abs(vb - va) * 100, "W": half * 100, "tasks": 1,
                     "items": len(ids), "draws": max(na, nb), "method": "paired bootstrap over items", "flags": flags,
                     "h319_read": True})
    for r in rows:
        r["m"] = None if r["W"] is None else max(r["F"], r["W"])
    return rows, incomplete, pa + pb


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "pair":
        sys.exit(__doc__)
    key_a, key_b = sys.argv[2], sys.argv[3]
    rows, incomplete, problems = pair(key_a, key_b)
    print(f"{'band':22s} {key_a:>9s} {key_b:>9s} {'B-A':>7s} {'F':>6s} {'W':>6s} {'m':>6s}  tasks items draws  method / flags")
    for r in rows:
        w = "   n/a" if r["W"] is None else f"{r['W']:6.2f}"
        m = "   n/a" if r["m"] is None else f"{r['m']:6.2f}"
        print(f"{('* ' if r['h319_read'] else '  ') + r['band']:22s} {r['a']:9.2f} {r['b']:9.2f} {r['b'] - r['a']:+7.2f} "
              f"{r['F']:6.2f} {w} {m}  {r['tasks']:5d} {r['items']:5d} {r['draws']:5d}  {r['method']}"
              + (f"  [{', '.join(r['flags'])}]" if r["flags"] else ""))
    print("* = a read of H319's results table (the bands H321 registers a margin for)")
    for name, na, nb, n in incomplete:
        print(f"incomplete, no margin: {name}: {key_a} has {na} of {n} cells, {key_b} has {nb}")
    for p in problems:
        print("unreadable:", p)
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump({"a": key_a, "b": key_b, "rows": rows, "incomplete": incomplete, "problems": problems},
                  open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
