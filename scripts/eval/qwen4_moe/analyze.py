"""Offline read of the parity outputs: SGLang (prefill/teacher-forced and decode paths) and HF bf16 against HF fp32.

python analyze.py SGLANG_PARITY_JSON HF_BF16_RESULT_JSON HF_FP32_RESULT_JSON
(sglang_parity.json from a phase A run; parity_result_<label>_hf{bfloat16,float32}.json from phase B)
"""

import json
import statistics
import sys

NEAR_TIE = 0.1


def read_json(path):
    with open(path) as f:
        return json.load(f)


def group(name):
    if name.endswith("30k") or "30k_" in name:
        return "30k"
    if name.endswith("4k"):
        return "4k"
    return "short"


def summarize(xs):
    if not xs:
        return "n=0"
    s = sorted(xs)
    return (
        f"n={len(xs)} mean={statistics.fmean(xs):.4f} median={s[len(s) // 2]:.4f} "
        f"p99={s[min(len(s) - 1, int(0.99 * len(s)))]:.3f} max={s[-1]:.3f}"
    )


def main(sgl_path, bf16_path, fp32_path):
    sgl = {r["name"]: r for r in read_json(sgl_path)}
    hb = {p["name"]: p for p in read_json(bf16_path)["per_prompt"]}
    hf = {p["name"]: p for p in read_json(fp32_path)["per_prompt"]}
    acc = {}

    def add(key, v):
        acc.setdefault(key, []).append(v)

    top1 = {}

    def t1(key, agree, margin):
        a = top1.setdefault(key, [0, 0, 0])  # agree, near-tie disagree, real disagree
        if agree:
            a[0] += 1
        elif margin < NEAR_TIE:
            a[1] += 1
        else:
            a[2] += 1

    for name, r in sgl.items():
        if name not in hf or "positions" not in hf[name]:
            continue
        g = group(name)
        n_prompt = len(r["prompt_ids"])
        pos0 = r["tf_pos0"]
        f32 = {p[0]: p for p in hf[name]["positions"]}
        b16 = {p[0]: p for p in hb[name]["positions"]}
        for pos, ref_lp, ref_top, sgl_lp in f32.values():
            region = "cont" if pos >= n_prompt else "prompt"
            add(("sglang_prefill", region, g), abs(sgl_lp - ref_lp))
            add(("hf_bf16", region, g), abs(b16[pos][1] - ref_lp))
            ref_arg, ref_best = ref_top[0][1], ref_top[0][0]
            k = pos - pos0
            stop = r["tf_top5"][k] if 0 <= k < len(r["tf_top5"]) else []
            if stop:
                s_arg = stop[0][1]
                # margin in the fp32 reference between its top-1 and SGLang's top-1 (lower bound if not in ref top-5)
                ref_lp_s = next((lp for lp, i in ref_top if i == s_arg), ref_top[-1][0])
                t1(("sglang_prefill", region), s_arg == ref_arg, ref_best - ref_lp_s)
            b_arg = b16[pos][2][0][1]
            ref_lp_b = next((lp for lp, i in ref_top if i == b_arg), ref_top[-1][0])
            t1(("hf_bf16", region), b_arg == ref_arg, ref_best - ref_lp_b)
            if region == "cont":
                j = pos - n_prompt
                add(("sglang_decode", "cont", g), abs(r["decode_lp"][j] - ref_lp))
                cid = r["cont_ids"][j]
                ref_lp_c = next((lp for lp, i in ref_top if i == cid), ref_top[-1][0])
                t1(("sglang_decode_greedy", "cont"), cid == ref_arg, ref_best - ref_lp_c)

    print(f"|logprob(actual token) - HF fp32| in nats; near-tie = reference top-1 margin < {NEAR_TIE}")
    for path in ("sglang_prefill", "sglang_decode", "hf_bf16"):
        for region in ("prompt", "cont"):
            xs = [v for (p, rg, g), vs in acc.items() if p == path and rg == region for v in vs]
            if xs:
                print(f"{path:16s} {region:6s} all   {summarize(xs)}")
            for g in ("short", "4k", "30k"):
                if (path, region, g) in acc:
                    print(f"{path:16s} {region:6s} {g:5s} {summarize(acc[(path, region, g)])}")
    print("top-1 vs HF fp32 argmax: [agree, near-tie disagree, real disagree]")
    for k, v in sorted(top1.items()):
        print(f"  {k[0]:22s} {k[1]:6s} {v}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
