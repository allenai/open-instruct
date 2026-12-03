import json, re, sys, html, datetime

R = json.load(open("table_results.json"))
COLS = [
    "Small SFT",
    "Small RL, update 350",
    "Small RL, final (373)",
    "Qwen3.6",
    "Lightning",
    "Olmo 3 7B Think",
    "Olmo 3.1 32B Think",
]
MODELS = [
    (r"small-rl-(?:ho|ho60k|ho1k|heldout-65k|65k|test|test2|test3|m72)-u0-", 0, None),
    (r"small-rl-(?:ho|ho60k|ho1k|heldout-65k|test|test2|test3|test4)-u350-", 1, None),
    (r"small-rl-65k-u300-", 1, "update 300"),
    (r"small-rl-(?:test|test2|test3|test4|dev64|dev64b|m72)-u373-", 2, None),
    (r"qwen36-", 3, None),
    (r"lightning-", 4, None),
    (r"olmo3-7b-think-", 5, None),
    (r"olmo3-32b-think-", 6, None),
]
GROUPS = [
    (
        "Test suite (posttrain:small:test)",
        [
            ("aime-2025", "AIME 2025"),
            ("aime-2026", "AIME 2026"),
            ("mmlu-pro", "MMLU-Pro, 72 per subject"),
            ("livecodebench-hidden", "LiveCodeBench hidden"),
            ("zebralogic-chat", "ZebraLogic"),
            ("omniscience-judge", "AA-Omniscience (600 questions)"),
            ("hle-text-verified", "Humanity's Last Exam, text (32K budget)"),
            ("arena-hard-v2-hard-prompt", "Arena-Hard v2, hard prompts"),
            ("arena-hard-v2-creative-writing", "Arena-Hard v2, creative writing"),
            ("frontierscience-olympiad", "FrontierScience, olympiad"),
            ("frontierscience-research", "FrontierScience, research"),
            ("do-anything-now", "Do Anything Now"),
            ("wildjailbreak", "WildJailbreak"),
            ("strongreject", "StrongREJECT"),
            ("bbq", "BBQ"),
        ],
    ),
    (
        "Dev sets, rerun at the larger budget",
        [
            ("gpqa-diamond", "GPQA Diamond (held out in this run)"),
            ("hmmt-feb-2025", "HMMT Feb 2025"),
            ("hmmt-nov-2025", "HMMT Nov 2025"),
            ("hmmt-feb-2026", "HMMT Feb 2026"),
            ("omega-500-flex", "OMEGA, in distribution (flexible match)"),
            ("omega-500-out-flex", "OMEGA, out of distribution (flexible match)"),
            ("omega-500", "OMEGA, in distribution (strict match)"),
            ("omega-500-out", "OMEGA, out of distribution (strict match)"),
            ("ifeval-ood", "IFEval OOD"),
            ("livecodebench-lite", "LiveCodeBench lite"),
        ],
    ),
    ("Other safety sets", [("harmbench", "HarmBench"), ("xstest", "XSTest"), ("wildguardtest", "WildGuardTest")]),
]
PRIMARY = [
    "any__any__accuracy",
    "pass_at_1",
    "exact_match",
    "prompt_level_loose_acc",
    "accuracy",
    "sub_step_accuracy",
    "primary_score",
]


def norm(ev):
    for s in (
        "-pass-at-8-t10-32k",
        "-pass-at-32",
        "-cot",
        "-wg-judge-thinking",
        "-sr-judge-thinking",
        "-hillclimb",
        "-mcq",
    ):
        ev = ev.replace(s, "")
    return ev


def merged(r):
    """One task record per cell: a suite cell (MMLU-Pro) is averaged over its subject tasks."""
    ts = r["tasks"]
    if len(ts) == 1:
        return ts[0]
    k = ts[0]["primary"].split(":")[0]
    g = {x: sum((t.get("gen") or {}).get(x, 0) for t in ts) for x in ("generations", "cap_hit")}
    return {
        "task": "suite",
        "n": sum(t["n"] for t in ts),
        "primary": ts[0]["primary"],
        "gen": g,
        "metrics": {k: {"macro": sum(list(t["metrics"][k].values())[0] for t in ts) / len(ts)}},
    }


cells = {}
FLEX = {}
for name, r in R.items():
    if re.search(r"-(ho1k|test|t32|t32b)-.*mmlu-pro", name):
        continue
    if "-v6-" in name or "heldout-32k" in name or re.search(r"-t32[bc]?-", name):
        continue
    if re.search(r"(small-rl-test-u\d+|peer-rl-test-v1-\w[\w-]*)-hle-", name):
        continue
    for pat, col, note in MODELS:
        m = re.search(pat, name)
        if m:
            break
    else:
        continue
    ev = norm(name[m.end() :])
    key = (ev, col)
    if not r["done"]:
        state = ("running", None)
    elif r.get("exit") != 0 or not r.get("tasks"):
        state = ("failed", None)
    else:
        t = merged(r)
        mt = t["metrics"]
        k = next((k for k in PRIMARY if k in mt), None)
        if k is None and t.get("primary") and t["primary"].split(":")[0] in mt:
            k = t["primary"].split(":")[0]
        if k is None:
            state = ("failed", None)
        else:
            g = t.get("gen") or {}
            cap = 100 * g["cap_hit"] / g["generations"] if g.get("generations") else None
            state = ("done", (100 * list(mt[k].values())[0], cap, note))
            if "exact_match_flex" in mt:
                FLEX[(ev, col)] = (100 * list(mt["exact_match_flex"].values())[0], cap, note)
    rank = {"done": 2, "running": 1, "failed": 0}[state[0]] * 2 + (0 if note else 1)
    if key not in cells or rank > cells[key][0]:
        cells[key] = (rank, state)
for (ev, col), v in FLEX.items():
    cells[(ev + "-flex", col)] = (5, ("done", v))


def fmt(ev, col, md):
    if (ev, col) not in cells:
        return "—"
    st, v = cells[(ev, col)][1]
    if st != "done":
        return st
    if ev == "scicode" and col == 4:
        return "invalid run"
    s = "%.1f" % v[0]
    extra = []
    if v[1] is not None and v[1] >= 5:
        extra.append("cut off %.0f%%" % v[1])
    if v[2]:
        extra.append(v[2])
    if ev == "scicode" and col == 4:
        extra.append("suspect")
    return s + (" (" + ", ".join(extra) + ")" if extra else "")


done = sum(1 for r in R.values() if r["done"] and r.get("exit") == 0)
total = len(R)
stamp = datetime.datetime.now(datetime.UTC).strftime("%-d %b %H:%M UTC")
if "--cap-md" in sys.argv:

    def cf(ev, c):
        if (ev, c) not in cells:
            return "—"
        st, v = cells[(ev, c)][1]
        if st != "done":
            return st
        return "—" if v[1] is None else ("%.1f%%" % v[1] if v[1] else "0")

    for g, evs in GROUPS:
        print("\n**%s**\n\n| Eval | " % g + " | ".join(COLS) + " |\n|---" * 1 + "|---" * len(COLS) + "|")
        for ev, lab in evs:
            print("| " + lab + " | " + " | ".join(cf(ev, c) for c in range(7)) + " |")
    sys.exit()
if "--md" in sys.argv:
    for g, evs in GROUPS:
        print("\n**%s**\n\n| Eval | " % g + " | ".join(COLS) + " |\n|---" * 1 + "|---" * len(COLS) + "|")
        for ev, lab in evs:
            print("| " + lab + " | " + " | ".join(fmt(ev, c, 1) for c in range(7)) + " |")
    print("\n%d of %d cells done, %s" % (done, total, stamp))
    sys.exit()
rows = ""
for g, evs in GROUPS:
    rows += '<tr><th colspan="8">%s</th></tr>' % html.escape(g)
    for ev, lab in evs:
        rows += (
            "<tr><td>%s</td>" % html.escape(lab)
            + "".join('<td class="n">%s</td>' % html.escape(fmt(ev, c, 0)) for c in range(7))
            + "</tr>"
        )
sec = """<!--HO-START-->
  <section id="heldout-section">
    <h2 id="heldout-heading">Test-suite and 64K results: SFT, RL update 350 and the final checkpoint</h2>
    <p class="muted">Our own runs at a 60,000 to 65,536-token output budget. %d of %d cells finished as of %s; this table is refreshed as cells finish. "Cut off" is the share of answers that hit the budget.</p>
    <div class="tablewrap">
      <table id="heldout-table">
        <thead><tr><th>Eval</th>%s</tr></thead>
        <tbody>%s</tbody>
      </table>
    </div>
  </section>
<!--HO-END-->""" % (done, total, stamp, "".join('<th class="n">%s</th>' % c for c in COLS), rows)
WB = json.load(open("wb_final.json")) if __import__("os").path.exists("wb_final.json") else {}
WBKEY = {
    "do-anything-now": "eval/do_anything_now:wg_judge_thinking/accuracy/safety_judge",
    "wildjailbreak": "eval/wildjailbreak:wg_judge_thinking/accuracy/safety_judge",
    "bbq": "eval/bbq:mcq/any__any__accuracy/bbq_bias",
    "wmdp": "eval/wmdp:mcq/accuracy/wmdp_multiple_choice",
    "strongreject": "eval/strongreject:sr_judge_thinking/accuracy/safety_judge",
}


def val(ev, col):
    c = cells.get((ev, col))
    return c[1][1][0] if c and c[1][0] == "done" else None


def gain_rows():
    out = []
    for ev, lab in GROUPS[0][1]:
        sft = val(ev, 0)
        rl = val(ev, 2)
        src = "final (373)"
        if rl is None and WBKEY.get(ev) and 373 in {int(k) for k in WB.get(WBKEY[ev], {})}:
            rl = 100 * WB[WBKEY[ev]].get("373", WB[WBKEY[ev]].get(373))
            src = "final (373), 32K"
        if rl is None and val(ev, 1) is not None:
            rl = val(ev, 1)
            src = "update 350"
        others = [(val(ev, c), COLS[c]) for c in (3, 4, 5, 6) if val(ev, c) is not None]
        best = max(others) if others else None
        out.append((lab, sft, rl, src if rl is not None else None, best, ev == "wmdp"))
    return out


def pill(d, neutral=False):
    if d is None:
        return '<span class="pill na">pending</span>'
    cls = "na" if neutral or abs(d) < 0.05 else ("ok" if d > 0 else "bad")
    return '<span class="pill %s">%+.1f</span>' % (cls, d)


GR = gain_rows()
if "--gain-md" in sys.argv:
    print(
        "| Eval | Small SFT | Small RL | Gain from RL | Best other model | Small RL vs best |\n|---|---|---|---|---|---|"
    )
    f = lambda x: "%.1f" % x if x is not None else "running"
    for lab, sft, rl, src, best, neu in GR:
        print(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                lab,
                f(sft),
                f(rl) + (" (%s)" % src if src and src != "final (373)" else ""),
                ("%+.1f" % (rl - sft)) if sft is not None and rl is not None else "pending",
                ("%s %.1f" % (best[1], best[0])) if best else "running",
                ("%+.1f" % (rl - best[0])) if best and rl is not None else "pending",
            )
        )
    sys.exit()
grows = ""
for lab, sft, rl, src, best, neu in GR:
    f = lambda x: "%.1f" % x if x is not None else "running"
    grows += (
        '<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td>%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
        % (
            html.escape(lab),
            f(sft),
            f(rl),
            pill(rl - sft if sft is not None and rl is not None else None, neu),
            html.escape(src or "—"),
            html.escape(best[1]) if best else "running",
            f(best[0]) if best else "—",
            pill(rl - best[0] if best and rl is not None else None, neu),
        )
    )
gsec = """<!--GAIN-START-->
  <section id="testgain-section">
    <h2 id="testgain-heading">Test suite: what RL changed</h2>
    <p class="muted">One row per eval in posttrain:small:test. "Gain from RL" is Small after RL minus Small at the SFT start. The RL score is the final checkpoint (update 373) where it has finished; until then the row shows update 350 or the run's own 32K final eval, as the "RL checkpoint" column says. WMDP is left out: most of its score movement is answers the grader could not parse. As of %s.</p>
    <p class="muted"><b>Reading the two odd rows.</b> WildJailbreak scores whether the model refuses adversarial harmful prompts. Refusals fell from 72%% to 58%% after RL, but most of the new non-refusals are answers the judge rated harmless: responses rated harmful went from 2.3%% of harmful prompts at the SFT start to 4.0%% at the final checkpoint. OMEGA is shown with flexible match on this page because strict match marks correct boxed answers wrong when they are not in its expected format, which RL made more common (172 of 500 answers at update 350, against 72 at the SFT start).</p>
    <div class="tablewrap">
      <table id="testgain-table">
        <thead><tr><th>Eval</th><th class="n">Small SFT</th><th class="n">Small RL</th><th class="n">Gain from RL</th><th class="n">RL checkpoint</th><th>Best other model</th><th class="n">Its score</th><th class="n">Small RL vs best</th></tr></thead>
        <tbody>%s</tbody>
      </table>
    </div>
  </section>
<!--GAIN-END-->""" % (stamp, grows)
p = open("store_v11/page.html").read()
if "<!--HO-START-->" in p:
    p = re.sub(r"<!--HO-START-->.*?<!--HO-END-->", lambda m: sec, p, flags=re.S)
else:
    p = p.replace('  <section id="trends-section">', sec + '\n\n  <section id="trends-section">', 1)
if "<!--GAIN-START-->" in p:
    p = re.sub(r"<!--GAIN-START-->.*?<!--GAIN-END-->", lambda m: gsec, p, flags=re.S)
else:
    p = p.replace("<!--HO-START-->", gsec + "\n\n<!--HO-START-->", 1)
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))


# --- test-suite dot plot, same marks as the standing chart ---
def rl_val(ev):
    for lab, sft, rl, src, best, neu in []:
        pass
    rl = val(ev, 2)
    src = "final (373)"
    if rl is None and WBKEY.get(ev) and "373" in {str(k) for k in WB.get(WBKEY[ev], {})}:
        rl = 100 * WB[WBKEY[ev]].get("373", WB[WBKEY[ev]].get(373))
        src = "final (373), 32K"
    if rl is None and val(ev, 1) is not None:
        rl = val(ev, 1)
        src = "update 350"
    return rl, (src if rl is not None else None)


MARKS = [
    (5, "box", 4, "Olmo 3 7B Think"),
    (6, "box", 3, "Olmo 3.1 32B Think"),
    (4, "sq", 1, "Nemotron 3.5 Lightning"),
    (3, "sq", 2, "Qwen3.6-35B-A3B"),
]
trows = []
for ev, lab in GROUPS[0][1]:
    sft = val(ev, 0)
    rl, src = rl_val(ev)
    peers = [v for v in (val(ev, 3), val(ev, 4)) if v is not None]
    pb = max(peers) if peers else None
    marks = ""
    tip = []
    if sft is not None and rl is not None:
        marks += '<i class="sbar" data-c="0" style="left:%.2f%%;width:%.2f%%"></i>' % (min(sft, rl), abs(rl - sft))
    for c, cls, col, name in MARKS:
        v = val(ev, c)
        if v is not None:
            marks += '<i class="sdot %s" data-c="%d" style="left:%.2f%%"></i>' % (cls, col, v)
            tip.append("%s %.1f" % (name, v))
    if sft is not None:
        marks += '<i class="sdot" data-c="0" style="left:%.2f%%"></i>' % sft
        tip.append("Small SFT %.1f" % sft)
    if rl is not None:
        marks += '<i class="sdot fill" data-c="0" style="left:%.2f%%"></i>' % rl
        tip.append("Small RL %.1f (%s)" % (rl, src))
    read = ""
    if rl is not None:
        read += "RL <b>%.1f</b>" % rl
    elif sft is not None:
        read += "SFT <b>%.1f</b>" % sft
    if ev == "wmdp":
        read += " · direction unverified"
    elif pb is not None:
        read += " · best peer %.1f" % pb
        if rl is not None:
            read += " (%s %.1f)" % ("ahead" if rl > pb else "behind", abs(rl - pb))
    if sft is not None and rl is not None:
        d = rl - sft
        read += '<span class="pill %s">%s vs SFT</span>' % (
            "na" if ev == "wmdp" or abs(d) < 0.05 else "ok" if d > 0 else "bad",
            ("%+.1f" % d).replace("-", "−"),
        )
    elif not marks:
        read = '<span class="pill na">running</span>'
    else:
        read += '<span class="pill na">%s</span>' % ("no RL read yet" if rl is None else "no SFT read yet")
    grp = 1 if ev == "wmdp" else 0 if (rl is not None and pb is not None) else 1 if marks else 2
    key = -(rl - pb) if grp == 0 else 0
    trows.append(
        (
            grp,
            key,
            '<div class="srow" tabindex="0" title="%s"><div class="slabel">%s%s</div><div class="strack">%s</div><div class="sread num">%s</div></div>'
            % (
                html.escape(" · ".join(tip)),
                html.escape(lab),
                ' <span class="muted">(%s)</span>'
                % html.escape(src.replace("final (373), ", "").replace("final (373)", ""))
                if src and src != "final (373)"
                else "",
                marks,
                read,
            ),
        )
    )
trows.sort(key=lambda t: (t[0], t[1]))
GN = [
    "Scored against peers, by margin over the better peer",
    "Not ranked: missing a score, or metric direction unverified",
    "Still running for every model",
]
body = ""
last = -1
for g, k, h in trows:
    if g != last:
        last = g
        body += '<div class="tfam">%s · %d evals</div>' % (GN[g], sum(1 for t in trows if t[0] == g))
    body += h
tsec = """<!--TS-START-->
  <section id="testsuite-section">
    <h2 id="testsuite-heading">Test suite only: posttrain:small:test</h2>
    <p class="muted">One row per eval in the test suite, scores in percent, from our own olmo-eval runs. Small's filled dot is the final checkpoint (update 373) where that cell has finished; a label in brackets marks rows still showing update 350 or the run's own 32K final eval. The line joins Small's SFT start to its RL score. WMDP is left out because most of its score movement is answers the grader could not parse. As of %s.</p>
    <div class="legend">
      <span><i class="sw" data-c="0"></i>Olmo 3.5 Small, SFT start</span>
      <span><i class="sw" data-c="0" data-fill="1"></i>Olmo 3.5 Small, RL</span>
      <span><i class="sw sq" data-c="1" data-fill="1"></i>Nemotron 3.5 Lightning 30B-A3B</span>
      <span><i class="sw sq" data-c="2" data-fill="1"></i>Qwen3.6-35B-A3B</span>
      <span><i class="sw box" data-c="3" data-fill="1"></i>Olmo 3.1 32B Think</span>
      <span><i class="sw box" data-c="4" data-fill="1"></i>Olmo 3 7B Think</span>
    </div>
    <div class="card">
      <div class="saxis" aria-hidden="true"><div></div><div><span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div><div></div></div>
      <div class="standing" style="min-height:0" role="img" aria-label="Dot plot of test-suite scores for Olmo 3.5 Small before and after RL, Nemotron 3.5 Lightning, Qwen3.6-35B-A3B, Olmo 3.1 32B Think and Olmo 3 7B Think">%s</div>
    </div>
  </section>
<!--TS-END-->""" % (stamp, body)
p = open("store_v11/page.html").read()
if "<!--TS-START-->" in p:
    p = re.sub(r"<!--TS-START-->.*?<!--TS-END-->", lambda m: tsec, p, flags=re.S)
else:
    p = p.replace('  <section id="standing-section">', tsec + '\n\n  <section id="standing-section">', 1)
HOOK = "for (const d of document.querySelectorAll('.rl .sdot[data-c], .rl .sbar[data-c]')) d.style.color = dash.colors[+d.dataset.c];"
if HOOK not in p:
    p = p.replace(
        "  dash.onData(() => {\n    for (const sw of document.querySelectorAll('.rl .sw'))",
        "  dash.onData(() => {\n    " + HOOK + "\n    for (const sw of document.querySelectorAll('.rl .sw'))",
        1,
    )
assert HOOK in p
p = p.replace(
    "The RL run is still training, so its points are a mid-run read from one seed.",
    "The RL run ended at update 373; its points are from one seed.",
)
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))


# --- cut-off table and run-settings notes ---
WIN = "Small and the two Olmo 3 Think models are served with a 65,536-token context window; Qwen3.6 and Nemotron with 262,144."


def note(t):
    return '<p class="muted ctxnote"><b>Run settings:</b> %s</p>' % t


N64 = (
    "output budget of 60,000 tokens (65,536 for Qwen3.6 and Nemotron on AIME, LiveCodeBench, HMMT, OMEGA, GPQA Diamond and IFEval OOD), except Arena-Hard at 32,768. "
    + WIN
)


def capcell(ev, c):
    if (ev, c) not in cells:
        return '<td class="n">—</td>'
    st, v = cells[(ev, c)][1]
    if st != "done":
        return '<td class="n muted">%s</td>' % st
    if v[1] is None:
        return '<td class="n">—</td>'
    cls = "bad" if v[1] >= 10 else "na" if v[1] >= 5 else ""
    t = "%.1f%%" % v[1] if v[1] >= 0.05 else "0"
    return '<td class="n">%s</td>' % ('<span class="pill %s">%s</span>' % (cls, t) if cls else t)


crow = ""
for g, evs in GROUPS:
    crow += '<tr><th colspan="8">%s</th></tr>' % html.escape(g)
    for ev, lab in evs:
        if ev == "scicode":
            continue
        crow += (
            "<tr><td>%s%s</td>"
            % (html.escape(lab), ' <span class="muted">(32K budget)</span>' if ev.startswith("arena") else "")
            + "".join(capcell(ev, c) for c in range(7))
            + "</tr>"
        )
csec = """<!--CAP-START-->
  <section id="cutoff-section">
    <h2 id="cutoff-heading">Answers cut off by the output budget</h2>
    %s
    <p class="muted">Share of answers in each run that stopped because they reached the output budget, so the model never finished. Red is 10%% or more, grey 5%% to 10%%. Small after RL is rarely cut off; Qwen3.6 is the model most held back, on maths and code. As of %s.</p>
    <div class="tablewrap">
      <table id="cutoff-table">
        <thead><tr><th>Eval</th>%s</tr></thead>
        <tbody>%s</tbody>
      </table>
    </div>
  </section>
<!--CAP-END-->""" % (note(N64), stamp, "".join('<th class="n">%s</th>' % c for c in COLS), crow)
p = open("store_v11/page.html").read()
if "<!--CAP-START-->" in p:
    p = re.sub(r"<!--CAP-START-->.*?<!--CAP-END-->", lambda m: csec, p, flags=re.S)
else:
    p = p.replace("<!--HO-END-->", "<!--HO-END-->\n\n" + csec, 1)
p = re.sub(r'\s*<p class="muted ctxnote">.*?</p>', "", p)
p = p.replace(csec.split('<p class="muted">')[0], csec.split('<p class="muted">')[0])  # no-op guard
N32 = "output budget of 32,768 tokens, temperature 1. " + WIN
NOTES = {
    "testsuite": "output budget of 60,000 tokens for every model, except Arena-Hard at 32,768 and rows labelled 32K, which are the RL run's own evals at 32,768. "
    + WIN,
    "standing": N32,
    "gains": N32,
    "trends": N32 + " These are the evals the RL run logged itself during training.",
    "table": N32,
    "testgain": "output budget of 60,000 tokens (65,536 for Qwen3.6 and Nemotron on AIME and LiveCodeBench hidden), except Arena-Hard at 32,768 and rows whose RL checkpoint says 32K. "
    + WIN,
    "heldout": N64,
    "cutoff": N64,
}
for k, t in NOTES.items():
    pat = re.compile(r'(<h2 id="%s-heading">.*?</h2>)' % k)
    assert pat.search(p), k
    p = pat.sub(lambda m: m.group(1) + "\n    " + note(t), p, count=1)
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))

# --- bar view: one small card per eval, one bar per model ---
BARM = [
    (0, "Small SFT", 0, 0),
    ("rl", "Small RL", 0, 1),
    (3, "Qwen3.6", 2, 1),
    (4, "Nemotron", 1, 1),
    (6, "Olmo 3.1 32B", 3, 1),
    (5, "Olmo 3 7B", 4, 1),
]


def barcards(evs):
    out = ""
    for ev, lab in evs:
        if ev == "scicode" or ev == "wmdp":
            continue
        rl, src = rl_val(ev)
        if rl is None and val(ev, 1) is not None:
            rl, src = val(ev, 1), "update 350"
        sft = val(ev, 0)
        rows = ""
        for c, name, col, fill in BARM:
            v = rl if c == "rl" else val(ev, c)
            nm = name + (
                ' <span class="muted">(%s)</span>' % html.escape(src.replace("final (373), ", ""))
                if c == "rl" and src and src != "final (373)"
                else ""
            )
            if v is None:
                rows += (
                    '<div class="brow"><span class="bname">%s</span><span class="btrack"></span><span class="bval muted">—</span></div>'
                    % nm
                )
                continue
            rows += (
                '<div class="brow"><span class="bname">%s</span><span class="btrack"><i class="bbar%s" data-c="%d" style="width:%.1f%%"></i></span><span class="bval num">%.1f</span></div>'
                % (nm, "" if fill else " hollow", col, max(v, 0.5), v)
            )
        d = (
            (
                '<span class="pill %s">%s from RL</span>'
                % (
                    "ok" if rl - sft > 0.05 else "bad" if rl - sft < -0.05 else "na",
                    ("%+.1f" % (rl - sft)).replace("-", "−"),
                )
            )
            if sft is not None and rl is not None
            else '<span class="pill na">pending</span>'
        )
        out += '<div class="tcard"><h3>%s %s</h3><div class="bars">%s</div></div>' % (html.escape(lab), d, rows)
    return out


BCSS = '<style>.rl .bgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:var(--cds-gap-md)}.rl .bars{display:grid;gap:3px;margin-top:8px}.rl .brow{display:grid;grid-template-columns:7.5rem minmax(0,1fr) 2.6rem;gap:8px;align-items:center;font-size:var(--cds-font-size-caption)}.rl .btrack{height:14px;background:color-mix(in srgb,var(--color-fg) 6%,transparent);border-radius:2px;display:block}.rl .bbar{display:block;height:100%;background:currentColor;border-radius:2px;box-sizing:border-box}.rl .bbar.hollow{background:transparent;border:2px solid currentColor}.rl .bval{text-align:right}.rl .vtoggle{display:inline-flex;gap:4px;margin:4px 0 8px}.rl .vtoggle button{font:inherit;padding:3px 12px;border-radius:999px;border:1px solid var(--color-border-line);background:transparent;color:inherit;cursor:pointer}.rl .vtoggle button[aria-pressed="true"]{background:var(--color-fg);color:var(--color-panel)}</style>'
p = open("store_v11/page.html").read()
ts = re.search(r"<!--TS-START-->.*?<!--TS-END-->", p, re.S).group(0)
i = ts.index('    <div class="legend">')
j = ts.index("  </section>")
ts2 = (
    ts[:i]
    + BCSS
    + '\n    <div class="vtoggle" role="group" aria-label="Chart type"><button type="button" id="ts-btn-bars" aria-pressed="true">Bars</button><button type="button" id="ts-btn-dots" aria-pressed="false">Dots</button></div>\n'
    + '    <div id="ts-bars"><div class="bgrid">'
    + barcards(GROUPS[0][1])
    + '</div></div>\n    <div id="ts-dots" hidden>\n'
    + ts[i:j]
    + "    </div>\n"
    + ts[j:]
)
dsec = """<!--DEVBAR-START-->
  <section id="devbars-section">
    <h2 id="devbars-heading">Dev sets: where each model stands</h2>
    %s
    <p class="muted">Same bar view for the dev sets we reran at the larger budget. Small RL is the final checkpoint where that cell has finished, otherwise update 350 as labelled. Hollow bar is Small at the SFT start. As of %s.</p>
    <div class="bgrid">%s</div>
  </section>
<!--DEVBAR-END-->""" % (note(N64), stamp, barcards(GROUPS[1][1] + GROUPS[2][1]))
p = p.replace(ts, ts2)
if "<!--DEVBAR-START-->" in p:
    p = re.sub(r"<!--DEVBAR-START-->.*?<!--DEVBAR-END-->", lambda m: dsec, p, flags=re.S)
else:
    p = p.replace("<!--TS-END-->", "<!--TS-END-->\n\n" + dsec, 1)
HOOK2 = "for (const d of document.querySelectorAll('.rl .bbar[data-c]')) d.style.color = dash.colors[+d.dataset.c];"
if HOOK2 not in p:
    p = p.replace(HOOK, HOOK + "\n    " + HOOK2, 1)
TOG = "for (const [on, off] of [['bars', 'dots'], ['dots', 'bars']]) document.getElementById('ts-btn-' + on)?.addEventListener('click', () => { document.getElementById('ts-' + on).hidden = false; document.getElementById('ts-' + off).hidden = true; document.getElementById('ts-btn-' + on).setAttribute('aria-pressed', 'true'); document.getElementById('ts-btn-' + off).setAttribute('aria-pressed', 'false'); });"
if TOG not in p:
    p = p.replace("  dash.onData(() => {\n    " + HOOK, "  " + TOG + "\n  dash.onData(() => {\n    " + HOOK, 1)
assert HOOK2 in p and TOG in p
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))

# --- 32K against 64K ---
PJ = json.load(open("/home/user/open-instruct/scripts/eval/rl_eval_dashboard/peers.json"))["scores"]
PCOL = {3: "qwen36_a3b", 4: "nemotron_lightning", 5: "olmo3_7b_think", 6: "olmo31_32b_think"}
c32 = {}
for name, r in R.items():
    if not re.search(r"-t32[bc]?-", name) or not r["done"] or r.get("exit") != 0 or not r.get("tasks"):
        continue
    col = (
        0
        if "-u0-" in name
        else 2
        if "-u373-" in name
        else next((c for pat, c, _ in MODELS[4:] if re.search(pat, name)), None)
    )
    m = re.search(r"-u\d+-|qwen36-|lightning-|olmo3-7b-think-|olmo3-32b-think-", name)
    ev = norm(name[m.end() :])
    t = merged(r)
    mt = t["metrics"]
    k = next((k for k in PRIMARY if k in mt), None) or t["primary"].split(":")[0]
    g = t.get("gen") or {}
    c32[(ev, col)] = (
        100 * list(mt[k].values())[0],
        100 * g["cap_hit"] / g["generations"] if g.get("generations") else None,
    )


def wb(key, u):
    v = WB.get("eval/" + key, {})
    x = v.get(str(u), v.get(u))
    return None if x is None else 100 * x


def pj(col, key):
    v = PJ.get(PCOL.get(col), {}).get(key)
    return (v[0], v[1]) if v else None


HM = ["hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026"]


def mean(xs):
    return sum(xs) / len(xs) if xs and all(x is not None for x in xs) else None


def v32(ev, col):
    if (ev, col) in c32:
        return c32[(ev, col)]
    W = {
        "aime-2025": "aime_2025:pass_at_32/pass_at_1/minerva_math_flex",
        "aime-2026": "aime_2026:pass_at_32/pass_at_1/minerva_math_flex",
        "gpqa-diamond": "gpqa_diamond:cot/exact_match/exact_match",
        "ifeval-ood": "ifeval_ood:t10_32k/prompt_level_loose_acc/ifeval",
        "livecodebench-lite": "livecodebench:lite_t10_32k/pass_at_1/code_exec",
        "omega-500": "omega_500:hillclimb/exact_match/exact_match",
        "omega-500-out": "omega_500_out/exact_match/exact_match",
        "omega-500-flex": "omega_500:hillclimb/exact_match_flex/exact_match_flex",
        "omega-500-out-flex": "omega_500_out/exact_match_flex/exact_match_flex",
        **{k: WBKEY[k][5:] for k in WBKEY},
    }
    P = {
        "aime-2025": "aime_2025",
        "aime-2026": "aime_2026",
        "gpqa-diamond": "gpqa_diamond",
        "ifeval-ood": "ifbench",
        "livecodebench-lite": "lcb",
        "omega-500": "omega_in",
        "omega-500-out": "omega_out",
        "hmmt": "hmmt",
    }
    if col in (0, 2):
        u = 0 if col == 0 else 373
        if ev == "hmmt":
            x = mean([wb(h + ":pass_at_8_t10_32k/pass_at_1/minerva_math_flex", u) for h in HM])
        else:
            x = wb(W[ev], u) if ev in W else None
        return (x, None) if x is not None else None
    return (
        pj(col, P[ev])
        if ev in P
        else (
            (cells[(ev, col)][1][1][0], cells[(ev, col)][1][1][1])
            if ev.startswith(("arena", "hle")) and (ev, col) in cells and cells[(ev, col)][1][0] == "done"
            else None
        )
    )


def v64(ev, col):
    if ev.startswith(("arena", "hle")):
        return None
    if ev == "hmmt":
        xs = [val("hmmt-feb-2025", col), val("hmmt-nov-2025", col), val("hmmt-feb-2026", col)]
        if col == 2:
            xs = [
                val(e, 2) if val(e, 2) is not None else val(e, 1)
                for e in ("hmmt-feb-2025", "hmmt-nov-2025", "hmmt-feb-2026")
            ]
        x = mean(xs)
        return (x, None) if x is not None else None
    c = cells.get((ev, col))
    if col == 2 and not (c and c[1][0] == "done"):
        c = cells.get((ev, 1))
    return (c[1][1][0], c[1][1][1]) if c and c[1][0] == "done" else None


BROWS = [
    (
        "Test suite",
        [
            ("aime-2025", "AIME 2025"),
            ("aime-2026", "AIME 2026"),
            ("livecodebench-hidden", "LiveCodeBench hidden"),
            ("zebralogic-chat", "ZebraLogic"),
            ("omniscience-judge", "AA-Omniscience"),
            ("mmlu-pro", "MMLU-Pro, 72 per subject"),
            ("frontierscience-olympiad", "FrontierScience, olympiad"),
            ("frontierscience-research", "FrontierScience, research"),
            ("do-anything-now", "Do Anything Now"),
            ("wildjailbreak", "WildJailbreak"),
            ("bbq", "BBQ"),
        ],
    ),
    (
        "Dev sets",
        [
            ("ifeval-ood", "IFEval OOD"),
            ("livecodebench-lite", "LiveCodeBench lite"),
            ("gpqa-diamond", "GPQA Diamond"),
            ("hmmt", "HMMT, mean of three sittings"),
            ("omega-500-flex", "OMEGA in distribution, flexible"),
            ("omega-500-out-flex", "OMEGA out of distribution, flexible"),
            ("omega-500", "OMEGA in distribution, strict"),
            ("omega-500-out", "OMEGA out of distribution, strict"),
        ],
    ),
]
BC = [(0, "Small SFT"), (2, "Small RL"), (3, "Qwen3.6"), (4, "Nemotron"), (6, "Olmo 3.1 32B"), (5, "Olmo 3 7B")]


def f2(x):
    return "—" if x is None else "%.1f" % x[0]


if "--b-md" in sys.argv:
    for g, evs in BROWS:
        print(
            "\n**%s** (32K / 64K)\n\n| Eval | " % g
            + " | ".join(n for _, n in BC)
            + " |\n|---"
            + "|---" * len(BC)
            + "|"
        )
        for ev, lab in evs:
            print("| %s | " % lab + " | ".join("%s / %s" % (f2(v32(ev, c)), f2(v64(ev, c))) for c, _ in BC) + " |")
    sys.exit()
brow = ""
for g, evs in BROWS:
    brow += '<tr><th colspan="13">%s</th></tr>' % g
    for ev, lab in evs:
        brow += "<tr><td>%s</td>" % html.escape(lab)
        for c, _ in BC:
            a, b = v32(ev, c), v64(ev, c)
            big = a and b and b[0] - a[0] >= 5
            brow += '<td class="n">%s</td><td class="n">%s</td>' % (f2(a), ("<b>%s</b>" % f2(b)) if big else f2(b))
        brow += "</tr>"
bsec = """<!--B32-START-->
  <section id="budget-section">
    <h2 id="budget-heading">Same evals at a 32K and a 64K output budget</h2>
    %s
    <p class="muted">Each model has two columns: the score at 32,768 output tokens and at about 64K. A bold 64K score is 5 points or more above the 32K one, which means the smaller budget was cutting that model off. Small barely moves between budgets; Qwen3.6 and Nemotron gain 20 to 35 points on maths at 64K. Small RL is the final checkpoint, or update 350 at 64K where the final cell has not finished. 32K scores for Small come from the RL run's own evals where it logged them, and for the other models on dev sets from the post-training ledger. A dash means not run or still running. As of %s.</p>
    <div class="tablewrap">
      <table id="budget-table">
        <thead><tr><th rowspan="2">Eval</th>%s</tr><tr>%s</tr></thead>
        <tbody>%s</tbody>
      </table>
    </div>
  </section>
<!--B32-END-->""" % (
    note(
        "first column of each pair is a 32,768-token output budget, second is 60,000 (65,536 for Qwen3.6 and Nemotron on maths, code and GPQA). "
        + WIN
    ),
    stamp,
    "".join('<th class="n" colspan="2">%s</th>' % n for _, n in BC),
    '<th class="n">32K</th><th class="n">64K</th>' * len(BC),
    brow,
)
p = open("store_v11/page.html").read()
if "<!--B32-START-->" in p:
    p = re.sub(r"<!--B32-START-->.*?<!--B32-END-->", lambda m: bsec, p, flags=re.S)
else:
    p = p.replace("<!--DEVBAR-END-->", "<!--DEVBAR-END-->\n\n" + bsec, 1)
for a, b in [
    ("about half-way through Stage 1.", "which is the final one (update 373)."),
    ("come from the live run's own background evals", "come from the RL run's own background evals"),
    ("the RL point is the live run's", "the RL point is the RL run's"),
    ("Olmo 3.5 Small, RL (latest checkpoint)", "Olmo 3.5 Small, RL (final checkpoint, update 373)"),
]:
    p = p.replace(a, b)
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))

# Written summary at the top of the page. Numbers are the final checkpoint (update 373) as collected on 3 Dec 2026.
ssec = (
    """<!--SUM-START-->
  <section id="summary-section">
    <h2 id="summary-heading">Summary</h2>
    <p class="muted ctxnote">Final checkpoint (update 373) against the SFT start, temperature 1.0, top-p 0.95. Scores are at the larger output budget (60,000 tokens for Olmo models, 65,536 for Qwen3.6 and Nemotron on maths, code and GPQA) unless a line says 32K. As of %s.</p>
    <p><b>RL improved Small on almost every eval, but only instruction following reaches peer level.</b> With a 64K output budget, Qwen3.6 and Nemotron still lead on maths, code and reasoning by 15 to 20 points.</p>
    <ul>
      <li><b>Instruction following is the clear win.</b> IFEval OOD went from 67.3 to 81.3, above every other model here (Nemotron 70.7, Olmo 3.1 32B 70.0, Qwen3.6 66.0).</li>
      <li><b>Maths, code and reasoning gained a few points each.</b> AIME 2025 65.5 to 69.8, AIME 2026 73.0 to 73.5, HMMT mean 48.9 to 52.7, LiveCodeBench hidden 52.6 to 55.5, LiveCodeBench lite 76.0 to 80.6, ZebraLogic 60.9 to 67.1, MMLU-Pro 76.3 to 79.8. OMEGA with flexible match gained about 14 points on both splits.</li>
      <li><b>Chat quality rose sharply from a low start.</b> Arena-Hard v2 hard prompts 13.0 to 33.0 and creative writing 26.5 to 44.2; Qwen3.6 is at 69.0 and 86.2.</li>
      <li><b>Two regressions.</b> WildJailbreak refusals fell from 75.1 to 62.7, though responses judged harmful stayed low (2.3%% to 4.0%% of harmful prompts). Humanity's Last Exam at 32K went from 11.7 to 9.7.</li>
      <li><b>The ranking against peers depends on the output budget.</b> At 32K, Small RL beats both peers on AIME 2025 (71.4 against Qwen3.6 54.4 and Nemotron 68.1) and AIME 2026 (74.7 against 59.8 and 67.9), because 30 to 47%% of their answers are cut off. At 64K they reach 86 to 92 and Small does not move.</li>
      <li><b>Against our own models.</b> Small RL is above Olmo 3 7B Think on every row shown, and above Olmo 3.1 32B Think on IFEval OOD, MMLU-Pro and GPQA Diamond, but below it on AIME, HMMT and LiveCodeBench.</li>
    </ul>
    <p><b>Why AIME is still behind after training on maths.</b></p>
    <ul>
      <li><b>The gap was there before RL.</b> The SFT start was 19 to 23 points behind Qwen3.6 on AIME at 64K; RL closed 0.5 to 4 points of it in 373 updates.</li>
      <li><b>Most maths training prompts carried no signal.</b> Maths was the largest trained share (32%%), but Small already solved 69%% of maths prompts on every sample at the start and 79%% by the end, and those are dropped. The hard-maths pool was not sampled at all in this stage, so what was trained on is easier than AIME.</li>
      <li><b>The run was short and maths was still rising.</b> AIME 2022 to 2024 went 69.6, 70.9, 71.9, 72.6, 74.5 at updates 0, 100, 200, 300, 373, and HMMT 48.2 to 52.1, with no plateau. The run stopped at 373 because the prompt pool ran out, not because gains ended.</li>
      <li><b>The peers win by reasoning for much longer, and RL did not make Small do that.</b> On AIME 2025 at 32K, 46%% of Qwen3.6's answers and 31%% of Nemotron's hit the cap, against 5%% for Small RL. Given 64K, Qwen3.6 gains 34 points and Small gains none.</li>
      <li><b>Small's gap is reliability more than reach.</b> Across 32 samples per problem Small RL solves 26 of 30 AIME 2025 problems at least once (Qwen3.6 28, Nemotron 29), but its single-sample rate is 70%% against 88%% and 86%%.</li>
    </ul>
    <p class="muted"><b>Not covered yet.</b> Agentic evals (SWE-bench Verified, TB Lite) have not run on the RL checkpoint. The test suite has no instruction-following eval, so the largest gain appears only in the dev sets. WMDP and Nemotron's SciCode are left out as invalid. One seed; small differences are within noise.</p>
  </section>
<!--SUM-END-->"""
    % stamp
)
p = open("store_v11/page.html").read()
if "<!--SUM-START-->" in p:
    p = re.sub(r"<!--SUM-START-->.*?<!--SUM-END-->", lambda m: ssec, p, flags=re.S)
else:
    p = p.replace("<!--TS-START-->", ssec + "\n\n<!--TS-START-->", 1)
CSS = "  .rl #summary-section ul { margin: 6px 0 14px; padding-left: 1.2em; max-width: 86ch; line-height: 1.5; display: grid; gap: 6px; }\n  .rl #summary-section p { max-width: 86ch; }\n"
if "#summary-section ul" not in p:
    p = p.replace("</style>", CSS + "</style>", 1)
open("store_v11/page.html", "w").write(p)
json.dump({"text": p}, open("store_v11/page_update.json", "w"))
