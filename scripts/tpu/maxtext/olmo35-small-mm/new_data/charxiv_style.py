#!/usr/bin/env python3
"""CharXiv reasoning: how each run answers (short, reasoning written out, runaway) and the score per style.

usage: python3 -I charxiv_style.py CACHE name=EXPERIMENT_ID [name=EXPERIMENT_ID ...]
  CACHE   pair_margins.py's cache (evals/cache); each experiment must have been fetched

The eval runs with thinking=generate: the prompt ends at <think> and the model chooses whether to reason before it
answers, so a CharXiv score mixes chart reading with how often a run reasons. Styles by answer length: short (under
300 characters), written out (300 to 30,000), runaway (over 30,000: reasoning that never reaches an answer).
Per run: the count and score of each style. Then, for the first run against each other run, the cross-table on the
same questions (style of A by style of B: count, both scores, and the cell's contribution to B minus A in points),
and the same split by A's style alone. The saved text is everything the model generated after the prompt: on
2027-01-01 the jobs' generated-token totals gave 3.5 to 3.6 characters a token for the non-runaway answers of v5,
lowlr and H323 alike, so no reasoning is hidden in a stripped think block.
"""
import glob, json, sys

STYLES = ("short", "written out", "runaway")


def style(n_chars):
    return "short" if n_chars < 300 else ("written out" if n_chars <= 30000 else "runaway")


def load(cache, exp):
    f = glob.glob(cache + "/" + exp + "/predictions/*/charxiv_reasoning*.jsonl")[0]
    out = {}
    for line in open(f):
        r = json.loads(line)
        text = r["model_output"][0]["text"] or ""
        out[r["native_id"]] = (style(len(text)), float(r["instance_metrics"]["charxiv"]["charxiv"]))
    return out


def main():
    cache = sys.argv[1]
    runs = {}
    for a in sys.argv[2:]:
        name, exp = a.split("=")
        runs[name] = load(cache, exp)
    print("%-10s %6s  %s" % ("run", "score", "   ".join("%-24s" % s for s in STYLES)))
    for name, d in runs.items():
        cells = []
        for s in STYLES:
            v = [sc for st, sc in d.values() if st == s]
            cells.append("%-24s" % ("n=%4d score %5.1f" % (len(v), 100 * sum(v) / len(v)) if v else "n=   0"))
        allv = [sc for _, sc in d.values()]
        print("%-10s %6.1f  %s" % (name, 100 * sum(allv) / len(allv), "   ".join(cells)))
    names = list(runs)
    a = runs[names[0]]
    for nb in names[1:]:
        b = runs[nb]
        keys = sorted(set(a) & set(b))
        print("\n%s (A) against %s (B), %d questions both answered:" % (names[0], nb, len(keys)))
        print("  %-12s %-12s %5s %7s %7s %9s" % ("A's style", "B's style", "n", "A", "B", "B-A pts"))
        total = 0.0
        for sa in STYLES:
            for sb in STYLES:
                v = [(a[k][1], b[k][1]) for k in keys if a[k][0] == sa and b[k][0] == sb]
                if not v:
                    continue
                contrib = 100 * sum(y - x for x, y in v) / len(keys)
                total += contrib
                print("  %-12s %-12s %5d %7.1f %7.1f %+9.2f" % (sa, sb, len(v), 100 * sum(x for x, _ in v) / len(v),
                                                               100 * sum(y for _, y in v) / len(v), contrib))
        print("  %-12s %-12s %5d %7s %7s %+9.2f" % ("all", "", len(keys), "", "", total))
        print("  by A's style alone (the cleaner split: a cell above is chosen by both runs' behaviour):")
        for sa in STYLES:
            v = [(a[k][1], b[k][1]) for k in keys if a[k][0] == sa]
            if v:
                print("  %-12s %-12s %5d %7.1f %7.1f %+9.2f" % (sa, "any", len(v), 100 * sum(x for x, _ in v) / len(v),
                                                               100 * sum(y for _, y in v) / len(v),
                                                               100 * sum(y - x for x, y in v) / len(keys)))


if __name__ == "__main__":
    main()
