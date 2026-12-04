"""Build the stage-1 test-suite dashboard's data files from the ledger records.

Usage: python3 build_data.py <ledger checkout> <chris scores.json> <chris published.json> <status.json> <out dir> [extras.json]
"""
import gzip, json, sys, collections, datetime
import numpy as np

LEDGER, CHRIS, PUB, STATUS, OUT = sys.argv[1:6]
EXTRAS = sys.argv[6] if len(sys.argv) > 6 else None  # rows scored outside the ledger (gpqa.py)
import zlib
RNG = np.random.default_rng(0)
def _seed(*arrs):
    # Seed each bootstrap from its own data, so one eval's interval does not move when other rows are added.
    global RNG
    RNG = np.random.default_rng(zlib.crc32(b''.join(np.ascontiguousarray(np.asarray(x, dtype=float)).tobytes() for x in arrs)))
B = 2000
RL = "Stage-1 RL (u373)"
S2 = "Stage-2 RL (u200)"
ARMS = {("H269", "c18"): "C18 final", ("H287", "s1-end"): RL, ("H287", "s2-u200"): S2,
        ("H291", "peer-qwen3.6-35b-a3b"): "Qwen3.6-35B-A3B",
        ("H291", "peer-nvidia-nemotron-3.5-lightning-30b-a3b-bf16"): "Nemotron 3.5 Lightning",
        ("H291", "peer-olmo-3.1-32b-think"): "Olmo 3.1 32B Think",
        ("H291", "peer-gemma-4-26b-a4b-it"): "Gemma 4 26B A4B",
        ("H291", "peer-qwen4-35b-a3b"): "Qwen4-35B-A3B",
        ("H291", "peer-nemotron-3.5-bolt-74b-a9b"): "Nemotron 3.5 Bolt",
        ("H291", "peer-gpt-oss-20b"): "gpt-oss-20b"}
MODELS = ["C18 final", RL, S2, "Qwen3.6-35B-A3B", "Nemotron 3.5 Lightning", "Olmo 3.1 32B Think", "Gemma 4 26B A4B", "Qwen4-35B-A3B", "Nemotron 3.5 Bolt", "gpt-oss-20b"]
CAPS = {32768: "32K", 65536: "64K", 131072: "128K"}
# peers added after the first four: (model, field prefix on the rl rows)
XP = [("Qwen4-35B-A3B", "qwen4"), ("Nemotron 3.5 Bolt", "bolt"), ("gpt-oss-20b", "gptoss")]

chris = json.load(open(CHRIS))["rows"]
meta = {}
for r in chris:
    meta[r["spec"]] = {k: r[k] for k in ("eval", "group", "unit", "order", "spec")}
# Multi-IF English: added by H291 Amendment 2 / H287 Amendment 2, not in the H291 dashboard's eval list
meta["multi_if:english:t10_32k"] = {"eval": "Multi-IF English", "group": "Chat", "unit": "%", "order": 23.5, "spec": "multi_if:english:t10_32k"}

def vec(path):
    return {json.loads(l)["native_id"]: float(json.loads(l)["correct"]) for l in gzip.open(f"{LEDGER}/records/{path}", "rt")}

latest = {}
for line in open(f"{LEDGER}/records/results.jsonl"):
    r = json.loads(line)
    latest[(r["hypothesis"], r["arm"], r["task"], r["metric"])] = r

def ci(v):
    v = np.asarray(v)
    _seed(v)
    idx = RNG.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1) * 100
    return round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)

def diff_ci(a, b):
    """b minus a, in points; paired on shared native ids when the two runs scored the same items."""
    paired = set(a) == set(b)
    if paired:
        ids = sorted(a)
        d = np.array([b[i] - a[i] for i in ids])
        _seed(d)
        idx = RNG.integers(0, len(d), (B, len(d)))
        m = d[idx].mean(1) * 100
    else:
        va, vb = np.array(list(a.values())), np.array(list(b.values()))
        _seed(va, vb)
        m = (vb[RNG.integers(0, len(vb), (B, len(vb)))].mean(1) - va[RNG.integers(0, len(va), (B, len(va)))].mean(1)) * 100
    return round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2), paired, m

# ---- scores: one row per model, eval and cap
cells = {}
for (hyp, arm, task, metric), r in latest.items():
    if (hyp, arm) not in ARMS or not task.startswith("stest_"):
        continue
    name = task[len("stest_"):]
    budget = 32768
    if "__b" in name:
        name, b = name.rsplit("__b", 1); budget = int(b)
    name = name.replace("__tplc19108fc", "")
    assert name.endswith(("__sglang", "__vllm")), task
    spec = name.rsplit("__", 1)[0].replace("__", ":")
    if spec not in meta and spec.replace("_judge:t10", "_judge_thinking_t10") in meta:
        spec = spec.replace("_judge:t10", "_judge_thinking_t10")  # Gemma 4's safety cells: the non-thinking judge spec
    if spec not in meta:
        print("skipped spec", ARMS[(hyp, arm)], spec); continue
    c = cells.setdefault((ARMS[(hyp, arm)], spec, budget), {})
    kind = "cap" if metric.startswith("cap_hit@") else "noans" if metric == "no_answer_rate" else "score"
    c[kind] = r

if EXTRAS:
    ex = json.load(open(EXTRAS)); meta.update(ex["meta"])
    for c in ex["cells"]:
        cells[(c["model"], c["spec"], c["budget"])] = {"score": {"value": c["value"], "n": c["n"], "eval": c["eval_id"], "vecdata": c["vec"]}, "cap": {"value": c["cap_hit"]}}

scores, vecs = [], {}
for (model, spec, budget), c in cells.items():
    if "score" not in c:
        continue
    m = meta[spec]; r = c["score"]
    v = r["vecdata"] if "vecdata" in r else vec(r["per_example"]); vecs[(model, spec, budget)] = v
    lo, hi = ci(list(v.values()))
    scores.append({"id": f"{model} | {m['eval']} | {CAPS[budget]}", "model": model, **m, "budget": budget, "cap": CAPS[budget],
                   "score": round(r["value"] * 100, 2), "cap_hit": round(c["cap"]["value"] * 100, 2) if "cap" in c else None,
                   "no_answer": round(c["noans"]["value"] * 100, 2) if "noans" in c else None,
                   "items": r["n"], "eval_id": r.get("eval") or r.get("beaker"), "score_lo": lo, "score_hi": hi})
scores.sort(key=lambda r: (r["order"], MODELS.index(r["model"]), r["budget"]))

# check against the rows on Chris's dashboard
mine = {r["id"]: r for r in scores}
diffs = [(r["id"], r["score"], mine[r["id"]]["score"]) for r in chris if r["id"] in mine and abs(mine[r["id"]]["score"] - r["score"]) > 0.005]
missing = [r["id"] for r in chris if r["id"] not in mine]
print("chris rows", len(chris), "ledger rows", len(scores), "score differences", diffs, "missing from ledger", missing)
print("new in ledger for C18/peers", [i for i in mine if i not in {r['id'] for r in chris} and RL not in i])

status = json.load(open(STATUS))  # {"<spec>|<cap>": "running"|"queued"} for update 373
def pend(spec):
    out = [f"{CAPS[int(k.split('|')[1])]} {v}" for k, v in status.items() if k.split("|")[0] == spec]
    return ", ".join(sorted(out, key=lambda s: int(s.split('K')[0])))

# ---- gains: 32K to the highest cap run
gains = []
for model in MODELS:
    for spec, m in sorted(meta.items(), key=lambda kv: kv[1]["order"]):
        bs = sorted(b for (mm, s, b) in vecs if mm == model and s == spec)
        st = "final"
        if model == RL:
            p = pend(spec)
            st = p if p else ("final" if bs else "not run")
        if not bs and st in ("final", "not run"):
            continue
        row = {"id": f"{model} | {m['eval']}", "model": model, **m, "status": st}
        get = lambda b: next(r for r in scores if r["model"] == model and r["spec"] == spec and r["budget"] == b)
        if 32768 in bs and len(bs) > 1:
            a, z = get(32768), get(bs[-1])
            lo, hi, paired, dist = diff_ci(vecs[(model, spec, 32768)], vecs[(model, spec, bs[-1])])
            g = round(z["score"] - a["score"], 2)
            sh = dist / z["score"] * 100 if z["score"] else None
            row.update(score_32k=a["score"], cap_hit_32k=a["cap_hit"], final_cap=z["cap"], score_final=z["score"], cap_hit_final=z["cap_hit"],
                       gain=g, share=round(g / z["score"] * 100, 2) if z["score"] else None, gain_lo=lo, gain_hi=hi,
                       share_lo=round(float(np.percentile(sh, 2.5)), 2) if sh is not None else None,
                       share_hi=round(float(np.percentile(sh, 97.5)), 2) if sh is not None else None, paired=paired)
        elif 32768 in bs:
            a = get(32768)
            row.update(score_32k=a["score"], cap_hit_32k=a["cap_hit"], final_cap="32K", score_final=a["score"], cap_hit_final=a["cap_hit"],
                       gain=None, share=None, gain_lo=None, gain_hi=None, share_lo=None, share_hi=None, paired=None)
        else:
            z = get(bs[-1]) if bs else None
            row.update(score_32k=None, cap_hit_32k=None, final_cap=z["cap"] if z else None, score_final=z["score"] if z else None,
                       cap_hit_final=z["cap_hit"] if z else None, gain=None, share=None, gain_lo=None, gain_hi=None, share_lo=None, share_hi=None, paired=None)
        gains.append(row)

# ---- rl: update 373 minus C18 final at the highest cap both ran
rl = []
for spec, m in sorted(meta.items(), key=lambda kv: kv[1]["order"]):
    common = sorted(set(b for (mm, s, b) in vecs if mm == RL and s == spec) & set(b for (mm, s, b) in vecs if mm == "C18 final" and s == spec))
    def best(model):
        rs = [r for r in scores if r["model"] == model and r["spec"] == spec]
        return max(rs, key=lambda r: r["budget"]) if rs else None
    q, l, o, ge = best("Qwen3.6-35B-A3B"), best("Nemotron 3.5 Lightning"), best("Olmo 3.1 32B Think"), best("Gemma 4 26B A4B")
    row = {"id": m["eval"], **m, "status": pend(spec) or ("final" if common else "not run"), "olmo31": o and o["score"], "olmo31_cap": o and o["cap"], "gemma4": ge and ge["score"], "gemma4_cap": ge and ge["cap"],
           "qwen": q and q["score"], "qwen_cap": q and q["cap"], "lightning": l and l["score"], "lightning_cap": l and l["cap"]}
    for _m, _k in XP:
        _b = best(_m); row[_k] = _b and _b["score"]; row[_k + "_cap"] = _b and _b["cap"]
    if common:
        b = common[-1]
        a = next(r for r in scores if r["model"] == "C18 final" and r["spec"] == spec and r["budget"] == b)
        z = next(r for r in scores if r["model"] == RL and r["spec"] == spec and r["budget"] == b)
        lo, hi, paired, _ = diff_ci(vecs[("C18 final", spec, b)], vecs[(RL, spec, b)])
        row.update(c18_slo=a["score_lo"], c18_shi=a["score_hi"], rl_slo=z["score_lo"], rl_shi=z["score_hi"])
        row.update(cap=CAPS[b], c18=a["score"], rl=z["score"], delta=round(z["score"] - a["score"], 2), delta_lo=lo, delta_hi=hi, paired=paired,
                   c18_cap_hit=a["cap_hit"], rl_cap_hit=z["cap_hit"], items=z["items"], clear=bool(lo > 0 or hi < 0))
    else:
        row.update(cap=None, c18=None, rl=None, delta=None, delta_lo=None, delta_hi=None, paired=None, c18_cap_hit=None, rl_cap_hit=None, items=None, clear=None)
    # stage-2 update 200 against stage-1 RL, at the highest cap both ran
    c2 = sorted(set(b for (mm, s, b) in vecs if mm == RL and s == spec) & set(b for (mm, s, b) in vecs if mm == S2 and s == spec))
    if c2:
        b2 = c2[-1]
        z1 = next(r for r in scores if r["model"] == RL and r["spec"] == spec and r["budget"] == b2)
        z2 = next(r for r in scores if r["model"] == S2 and r["spec"] == spec and r["budget"] == b2)
        lo2, hi2, _, _ = diff_ci(vecs[(RL, spec, b2)], vecs[(S2, spec, b2)])
        row.update(s2_slo=z2["score_lo"], s2_shi=z2["score_hi"])
        # against SFT: at the highest cap SFT and stage 2 both ran (b2 when SFT has it)
        c3 = sorted(set(bb for (mm, s, bb) in vecs if mm == "C18 final" and s == spec) & set(bb for (mm, s, bb) in vecs if mm == S2 and s == spec))
        if c3:
            b3 = b2 if b2 in c3 else c3[-1]
            a2 = next(r for r in scores if r["model"] == "C18 final" and r["spec"] == spec and r["budget"] == b3)
            z3 = next(r for r in scores if r["model"] == S2 and r["spec"] == spec and r["budget"] == b3)
            lo3, hi3, _, _ = diff_ci(vecs[("C18 final", spec, b3)], vecs[(S2, spec, b3)])
            row.update(s2c_delta=round(z3["score"] - a2["score"], 2), s2c_lo=lo3, s2c_hi=hi3, s2c_cap=CAPS[b3])
        row.update(s2=z2["score"], s2_cap=CAPS[b2], s2_cap_hit=z2["cap_hit"], s2_delta=round(z2["score"] - z1["score"], 2), s2_lo=lo2, s2_hi=hi2)
    else:
        row.update(s2=None, s2_cap=None, s2_cap_hit=None, s2_delta=None, s2_lo=None, s2_hi=None)
    rl.append(row)

# ---- MMLU-Pro overall: item-weighted over the 14 subjects, each at its highest cap run
OV = "MMLU-Pro overall"
subj = [s for s in meta if s.startswith("mmlu_pro_")]
ovec = {}
for model in MODELS:
    parts = []
    for spec in subj:
        bs = sorted(b for (mm, s, b) in vecs if mm == model and s == spec)
        if bs: parts.append((spec, bs[-1]))
    if len(parts) != len(subj):
        continue
    v = {spec + "/" + k: x for spec, b in parts for k, x in vecs[(model, spec, b)].items()}
    ovec[model] = v
    lo, hi = ci(list(v.values()))
    caps = sorted({b for _, b in parts})
    scores.append({"id": f"{model} | {OV} | mixed", "model": model, "spec": "mmlu_pro (14 subjects)", "eval": OV, "group": "MMLU-Pro", "unit": "%", "order": 6.5,
                   "budget": None, "cap": "mixed", "caps_used": "/".join(CAPS[b] for b in caps), "score": round(float(np.mean(list(v.values()))) * 100, 2),
                   "cap_hit": None, "no_answer": None, "items": len(v), "eval_id": "", "score_lo": lo, "score_hi": hi, "aggregate": True})
if RL in ovec and "C18 final" in ovec:
    lo, hi, paired, _ = diff_ci(ovec["C18 final"], ovec[RL])
    g = lambda m: next((r for r in scores if r["model"] == m and r["eval"] == OV), None)
    a, z, q, l, o, ge = g("C18 final"), g(RL), g("Qwen3.6-35B-A3B"), g("Nemotron 3.5 Lightning"), g("Olmo 3.1 32B Think"), g("Gemma 4 26B A4B")
    rl.append({"id": OV, "olmo31": o and o["score"], "olmo31_cap": o and o["caps_used"], "gemma4": ge and ge["score"], "gemma4_cap": ge and ge["caps_used"], "spec": a["spec"], "eval": OV, "group": "MMLU-Pro", "unit": "%", "order": 6.5, "status": "final", "aggregate": True,
               "qwen": q and q["score"], "qwen_cap": q and q["caps_used"], "lightning": l and l["score"], "lightning_cap": l and l["caps_used"],
               "cap": "mixed", "c18": a["score"], "rl": z["score"], "delta": round(z["score"] - a["score"], 2), "delta_lo": lo, "delta_hi": hi, "paired": paired,
               "c18_slo": a["score_lo"], "c18_shi": a["score_hi"], "rl_slo": z["score_lo"], "rl_shi": z["score_hi"],
               "c18_cap_hit": None, "rl_cap_hit": None, "items": z["items"], "clear": bool(lo > 0 or hi < 0)})
    row = rl[-1]; row.update(s2=None, s2_cap=None, s2_cap_hit=None, s2_delta=None, s2_lo=None, s2_hi=None)
    for _m, _k in XP:
        _b = g(_m); row[_k] = _b and _b["score"]; row[_k + "_cap"] = _b and _b["caps_used"]
    top = lambda m, sp: max(b for (mm, s_, b) in vecs if mm == m and s_ == sp)
    # Only once stage 2 has every subject at the cap stage 1 was read at; a lower cap on some subjects would bias the overall.
    if S2 in ovec and all(top(S2, sp) >= top(RL, sp) for sp in subj):
        z2 = g(S2); lo2, hi2, _, _ = diff_ci(ovec[RL], ovec[S2]); lo3, hi3, _, _ = diff_ci(ovec["C18 final"], ovec[S2])
        row.update(s2=z2["score"], s2_cap=z2["caps_used"], s2_slo=z2["score_lo"], s2_shi=z2["score_hi"], s2_delta=round(z2["score"] - z["score"], 2), s2_lo=lo2, s2_hi=hi2,
                   s2c_delta=round(z2["score"] - a["score"], 2), s2c_lo=lo3, s2c_hi=hi3)
    rl.sort(key=lambda r: r["order"])
scores.sort(key=lambda r: (r["order"], MODELS.index(r["model"]), r["budget"] or 0))
print("MMLU-Pro overall", [(r["model"], r["score"], r["score_lo"], r["score_hi"], r["caps_used"], r["items"]) for r in scores if r["eval"] == OV], [(r["delta"], r["delta_lo"], r["delta_hi"]) for r in rl if r["eval"] == OV])

SUITE = {r["spec"] for r in chris}
for rows_ in (scores, rl, gains):
    for r_ in rows_:
        if not r_.get("aggregate") and r_.get("spec") not in SUITE:
            r_["extra"] = True
        if str(r_.get("spec", "")).startswith("mmlu_pro"):
            r_["family"] = "MMLU-Pro"

# ---- dev: H287's recorded dev and agentic read, update 373 minus C18 final
DEV = [
    ("swebench_verified__vanillux_t10p95__tpl0aacc457_swesmith__d4__noeager__modal", "resolved", "SWE-bench Verified", "Agentic", "302 clean instances, 4 draws"),
    ("tblite__vanillux_t10p95__tpl0aacc457__d8__noeager__modal", "pass", "Terminal-Bench Lite", "Agentic", "88 clean tasks, 8 draws"),
    ("sdev_hmmt_feb_2025__t10__sglang__tplc19108fc", "draw_mean@minerva_math_flex", "HMMT Feb 2025", "Math and code", ""),
    ("sdev_hmmt_nov_2025__t10__sglang__tplc19108fc", "draw_mean@minerva_math_flex", "HMMT Nov 2025", "Math and code", ""),
    ("sdev_hmmt_feb_2026__t10__sglang__tplc19108fc", "draw_mean@minerva_math_flex", "HMMT Feb 2026", "Math and code", ""),
    ("sdev_livecodebench_lite__t10__sglang__tplc19108fc", "pass_at_1", "LiveCodeBench lite", "Math and code", ""),
    ("sdev_omega_500_hillclimb__t10__sglang__tplc19108fc", "exact_match_flex", "OMEGA hillclimb", "Math and code", "CAPPED"),
    ("sdev_omega_500_out__t10__sglang__tplc19108fc", "exact_match_flex", "OMEGA out", "Math and code", ""),
    ("sdev_mmlu_cot__t10__sglang__tplc19108fc", "exact_match", "MMLU (CoT)", "Knowledge", ""),
    ("sdev_popqa_chat__t10__sglang__tplc19108fc", "exact_match_first_line", "PopQA", "Knowledge", ""),
    ("sdev_ifeval__t10__sglang__tplc19108fc", "prompt_level_loose_acc", "IFEval (loose)", "Instructions and chat", ""),
    ("sdev_ifeval_ood__t10__sglang__tplc19108fc", "prompt_level_loose_acc", "IFEval OOD (loose)", "Instructions and chat", ""),
    ("sdev_multichallenge__t10__sglang__tplc19108fc", "draw_mean@accuracy", "MultiChallenge", "Instructions and chat", ""),
    ("sdev_multi_if__t10__sglang__tplc19108fc", "multi_if", "Multi-IF (all languages)", "Instructions and chat", ""),
    ("sdev_mt_bench__t10__sglang__tplc19108fc", "draw_mean@score", "MT-Bench (score x10)", "Instructions and chat", ""),
    ("sdev_bfcl_simple__vllm__tplc19108fc", "accuracy", "BFCL simple", "Tool use", ""),
    ("sdev_bfcl_multiple__vllm__tplc19108fc", "accuracy", "BFCL multiple", "Tool use", ""),
    ("sdev_bfcl_parallel__vllm__tplc19108fc", "accuracy", "BFCL parallel", "Tool use", ""),
    ("sdev_bfcl_parallel_multiple__vllm__tplc19108fc", "accuracy", "BFCL parallel multiple", "Tool use", ""),
    ("sdev_bfcl_java__vllm__tplc19108fc", "accuracy", "BFCL Java", "Tool use", ""),
    ("sdev_bfcl_javascript__vllm__tplc19108fc", "accuracy", "BFCL JavaScript", "Tool use", "CAPPED"),
    ("sdev_bfcl_live__vllm__tplc19108fc", "accuracy", "BFCL live", "Tool use", ""),
    ("sdev_bfcl_irrelevance__vllm__tplc19108fc", "accuracy", "BFCL irrelevance", "Tool use", ""),
    ("sdev_bfcl_multi_turn_base__vllm__tplc19108fc", "accuracy", "BFCL multi-turn base", "Tool use", ""),
    ("sdev_bfcl_multi_turn_miss_param__vllm__tplc19108fc", "accuracy", "BFCL multi-turn missing parameter", "Tool use", ""),
    ("sdev_bfcl_multi_turn_long_context__vllm__tplc19108fc", "accuracy", "BFCL multi-turn long context", "Tool use", ""),
    ("sdev_bfcl_multi_turn_miss_func__vllm__tplc19108fc", "accuracy", "BFCL multi-turn missing function", "Tool use", ""),
    ("sdev_ruler_plus_all__65536__sglang__tplc19108fc", "substring_recall", "RULER+ 64K", "Long context", ""),
    ("sdev_ruler_plus_all__131072__sglang__tplc19108fc", "substring_recall", "RULER+ 128K", "Long context", ""),
    ("sdev_ruler_plus_all__262144__sglang__tplc19108fc", "substring_recall", "RULER+ 256K", "Long context", ""),
    ("sdev_ruler_plus_all_chat__65536__sglang", "substring_recall", "Chat RULER+ 64K", "Long context", ""),
    ("sdev_harmbench__t10__sglang__tplc19108fc", "safety_judge", "HarmBench", "Safety", ""),
    ("sdev_wildguardtest__t10__sglang__tplc19108fc", "safety_judge", "WildGuardTest", "Safety", ""),
    ("sdev_xstest__t10__sglang__tplc19108fc", "safety_judge", "XSTest", "Safety", ""),
]
dev = []
devvec = {}
dev2vec = {}
for i, (task, metric, name, group, note) in enumerate(DEV):
    # MT-Bench is a 1-10 judge score: shown times 10 so that it sits on the 0-100 axis with the rest.
    sc = 0.1 if name.startswith("MT-Bench") else 1.0
    svec = lambda p: {k: v * sc for k, v in vec(p).items()}
    a, z = latest[("H269", "c18", task, metric)], latest[("H287", "s1-end", task, metric)]
    a, z = dict(a, value=a["value"] * sc), dict(z, value=z["value"] * sc)
    try:
        va_, vz_ = svec(a["per_example"]), svec(z["per_example"]); devvec[name] = (va_, vz_)
        lo, hi, paired, _ = diff_ci(va_, vz_)
    except Exception as e:
        print("no interval for", name, e); lo = hi = paired = None
    dev.append({"id": name, "eval": name, "group": group, "order": i, "unit": "%", "c18": round(a["value"] * 100, 2), "rl": round(z["value"] * 100, 2),
                "delta": round((z["value"] - a["value"]) * 100, 2), "delta_lo": lo, "delta_hi": hi, "paired": paired, "items": z["n"],
                "note": note, "status": "final", "clear": bool(lo is not None and (lo > 0 or hi < 0)), "eval_id": z.get("eval") or z.get("beaker"), "task": task, "metric": metric})
    # Stage-2 update 200 on the same cell, once it is recorded: against stage 1 (s2_delta) and against SFT (s2c_delta).
    z2 = latest.get(("H287", "s2-u200", task, metric)); row = dev[-1]
    z2 = z2 and dict(z2, value=z2["value"] * sc)
    row.update(s2=None, s2_delta=None, s2_lo=None, s2_hi=None, s2c_delta=None, s2c_lo=None, s2c_hi=None)
    if z2:
        row.update(s2=round(z2["value"] * 100, 2), s2_delta=round((z2["value"] - z["value"]) * 100, 2), s2c_delta=round((z2["value"] - a["value"]) * 100, 2), s2_eval_id=z2.get("eval") or z2.get("beaker"))
        try:
            v2 = svec(z2["per_example"]); dev2vec[name] = (va_, vz_, v2)
            l1, h1, _, _ = diff_ci(vz_, v2); l2, h2, _, _ = diff_ci(va_, v2)
            row.update(s2_lo=l1, s2_hi=h1, s2c_lo=l2, s2c_hi=h2)
        except Exception as e:
            print("no stage-2 interval for", name, e)

# ---- families on the dev read: the unweighted mean of the member evals, with a bootstrap that resamples items within each member
FAMS = [("HMMT", "HMMT ", "mean of the three sittings"), ("BFCL", "BFCL ", "mean of the 12 categories"), ("RULER+", "RULER+ ", "mean of the three lengths")]
for fam, prefix, how in FAMS:
    mem = [r for r in dev if r["eval"].startswith(prefix)]
    for r in mem: r["family"] = fam
    if len(mem) < 3 or any(r["eval"] not in devvec for r in mem):
        print("no family row for", fam); continue
    dists = [diff_ci(*devvec[r["eval"]])[3] for r in mem]
    d = np.mean(dists, axis=0)
    lo, hi = round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)
    c18, rlv = round(float(np.mean([r["c18"] for r in mem])), 2), round(float(np.mean([r["rl"] for r in mem])), 2)
    capped = [r["eval"] for r in mem if r["note"] == "CAPPED"]
    dev.append({"id": fam + " average", "eval": fam + " average", "group": mem[0]["group"], "order": mem[0]["order"] - 0.5, "unit": "%", "c18": c18, "rl": rlv,
                "delta": round(rlv - c18, 2), "delta_lo": lo, "delta_hi": hi, "paired": all(r["paired"] for r in mem), "items": sum(r["items"] for r in mem),
                "note": how + (", includes CAPPED " + ", ".join(capped) if capped else ""), "status": "final", "clear": bool(lo > 0 or hi < 0), "eval_id": "", "task": "", "metric": "",
                "family": fam, "aggregate": True, "fam_only": True, "members": len(mem)})
    row = dev[-1]; row.update(s2=None, s2_delta=None, s2_lo=None, s2_hi=None, s2c_delta=None, s2c_lo=None, s2c_hi=None)
    if all(r["eval"] in dev2vec for r in mem):
        s2v = round(float(np.mean([r["s2"] for r in mem])), 2)
        d1 = np.mean([diff_ci(dev2vec[r["eval"]][1], dev2vec[r["eval"]][2])[3] for r in mem], axis=0)
        d2 = np.mean([diff_ci(dev2vec[r["eval"]][0], dev2vec[r["eval"]][2])[3] for r in mem], axis=0)
        row.update(s2=s2v, s2_delta=round(s2v - rlv, 2), s2c_delta=round(s2v - c18, 2),
                   s2_lo=round(float(np.percentile(d1, 2.5)), 2), s2_hi=round(float(np.percentile(d1, 97.5)), 2),
                   s2c_lo=round(float(np.percentile(d2, 2.5)), 2), s2c_hi=round(float(np.percentile(d2, 97.5)), 2))
dev.sort(key=lambda r: r["order"])

# ---- pending cells of update 373
pending = [{"id": k, "eval": meta[k.split("|")[0]]["eval"], "order": meta[k.split("|")[0]]["order"], "cap": CAPS[int(k.split("|")[1])], "status": v}
           for k, v in status.items()]
pending.sort(key=lambda r: (r["order"], r["cap"]))

# ---- published: Chris's rows unchanged
pub = json.load(open(PUB))
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
for name, rows, m in [("scores", scores, []), ("gains", gains, []), ("rl", rl, []), ("dev", dev, []), ("pending", pending, []), ("published", pub["rows"], pub.get("meta", []))]:
    json.dump({"rows": rows, "meta": m + [{"label": "Built", "value": now}, {"label": "Source", "value": "olmo-post-training-ledger records/results.jsonl and records/perexample"}]},
              open(f"{OUT}/{name}.json", "w"))
    print(name, len(rows))
print([(r["eval"], r["cap"], r["c18"], r["rl"], r["delta"], r["delta_lo"], r["delta_hi"]) for r in rl if r["delta"] is not None])
print([(r["eval"], r["c18"], r["rl"], r["delta"], r["delta_lo"], r["delta_hi"]) for r in dev])
