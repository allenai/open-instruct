"""Phase B (job-local transformers>=5.26): Transformers forward on the exact token ids phase A scored.

Usage: phase_b.py LABEL=DIR [LABEL=DIR ...]. For each DIR (a phase A output) reads sglang_parity.json, runs Qwen4MoeForConditionalGeneration (bf16, sdpa, no cache) once per
prompt over prompt+continuation, and compares per-position logprobs of the actual next token, greedy
(top-1) agreement and top-5 logprobs against SGLang's teacher-forced (prefill) and generation (decode) paths.
"""

import gc
import json
import os
import statistics
import sys
import time
import traceback

import torch
import transformers
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.utils import import_utils as iu

OUT = os.environ.get("RESULTS_DIR", "/results")
NEAR_TIE = 0.1  # nats: a top-1 disagreement where HF's own top-2 margin is below this counts as a near-tie


def log(*a):
    print("[phaseB]", *a, flush=True)


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {
        "n": len(xs),
        "mean": statistics.fmean(xs),
        "max": max(xs),
        "p99": sorted(xs)[min(len(xs) - 1, int(0.99 * len(xs)))],
    }


def read_json(path):
    with open(path) as f:
        return json.load(f)


def main(runs):
    summ = read_json(os.path.join(runs[0][1], "phase_a_summary.json"))
    path = summ["snapshot_path"]
    base = {
        "transformers": transformers.__version__,
        "transformers_file": transformers.__file__,
        "torch": torch.__version__,
    }
    res = dict(base)
    try:
        res["fla_available"] = bool(getattr(iu, "is_flash_linear_attention_available", lambda: None)())
        res["causal_conv1d_available"] = bool(getattr(iu, "is_causal_conv1d_available", lambda: None)())
    except Exception:  # noqa: BLE001
        pass
    log("versions", res)

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    # HF_DTYPES: reference precisions to run, in order (float32 gives the HF bf16 noise floor).
    for dname in os.environ.get("HF_DTYPES", "bfloat16").split(","):
        t = time.time()
        try:
            model = Qwen4MoeForConditionalGeneration.from_pretrained(
                path, dtype=getattr(torch, dname), device_map="cuda", attn_implementation="sdpa"
            )
        except Exception:  # noqa: BLE001
            log("load failed", dname, traceback.format_exc()[-1500:])
            continue
        model.eval()
        common = dict(res)
        common["hf_dtype"] = dname
        common["hf_load_s"] = round(time.time() - t, 1)
        common["attn_implementation"] = model.config._attn_implementation
        log("loaded", dname, "in", common["hf_load_s"], "s; mem GiB", round(torch.cuda.memory_allocated() / 2**30, 1))
        for label, d in runs:
            r = dict(common)
            r["label"], r["dir"] = label, d
            r["server_flags"] = read_json(os.path.join(d, "phase_a_summary.json")).get("flags")
            score(model, tok, read_json(os.path.join(d, "sglang_parity.json")), r, f"{label}_hf{dname}")
        del model
        gc.collect()
        torch.cuda.empty_cache()


def score(model, tok, par, res, label):
    per = []
    all_tf, all_dec, all_top5 = [], [], []
    for rec in par:
        out = {"name": rec["name"]}
        try:
            if "cont_ids" not in rec or rec.get("tf_pos0") is None:
                out["skipped"] = rec.get("gen_error") or rec.get("tf_error") or rec.get("exception") or "no tf"
                per.append(out)
                continue
            ids, cont = rec["prompt_ids"], rec["cont_ids"]
            # Same chat-template ids from this transformers version's tokenizer?
            ids526 = tok.apply_chat_template(
                rec["messages"], add_generation_prompt=True, tokenize=True, return_dict=True, **rec["kwargs"]
            )["input_ids"]
            ids526 = list(ids526[0]) if ids526 and isinstance(ids526[0], list) else list(ids526)
            out["template_ids_equal_tf526"] = ids526 == ids
            out["n_prompt"], out["n_cont"] = len(ids), len(cont)
            full = ids + cont
            pos0 = rec["tf_pos0"]
            n = len(rec["tf_lp"])
            first = max(pos0, 1)
            keep = len(full) - first + 1  # logits for positions first-1 .. end
            x = torch.tensor([full], device="cuda")
            torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                o = model(input_ids=x, use_cache=False, logits_to_keep=keep)
            torch.cuda.synchronize()
            out["hf_forward_s"] = round(time.time() - t, 2)
            lp = torch.log_softmax(o.logits[0, :-1].float(), dim=-1)  # row r predicts full[first + r]
            del o
            tf_d, top1_agree, top1_n, ties, real_dis, top5_d, overlap = [], 0, 0, [], [], [], []
            # Per-position HF values for offline analysis: [pos, hf_lp(actual), [[lp, id] x5], sgl_tf_lp]
            out["positions"] = []
            for k in range(n):
                pos = pos0 + k
                if pos < first or rec["tf_lp"][k] is None:
                    continue
                r = pos - first
                row = lp[r]
                hf_lp = row[full[pos]].item()
                tf_d.append(abs(hf_lp - rec["tf_lp"][k]))
                h5v, h5i = row.topk(5)
                out["positions"].append(
                    [pos, hf_lp, [[a, b] for a, b in zip(h5v.tolist(), h5i.tolist())], rec["tf_lp"][k]]
                )
                top = rec["tf_top5"][k] if k < len(rec["tf_top5"]) else []
                if top:
                    hv, hi = row.topk(5)
                    hi = hi.tolist()
                    hv = hv.tolist()
                    s_top1 = top[0][1]
                    top1_n += 1
                    if s_top1 == hi[0]:
                        top1_agree += 1
                    else:
                        margin = hv[0] - row[s_top1].item()
                        (ties if margin < NEAR_TIE else real_dis).append(
                            {
                                "pos": pos,
                                "hf_top1": hi[0],
                                "sgl_top1": s_top1,
                                "hf_margin": round(margin, 4),
                                "in_cont": pos >= len(ids),
                            }
                        )
                    for slp, sid in top:
                        top5_d.append(abs(row[sid].item() - slp))
                    overlap.append(len(set(hi) & {y[1] for y in top}))
            dec_d = []
            for j, (cid, dlp) in enumerate(zip(cont, rec["decode_lp"])):
                pos = len(ids) + j
                if pos >= first and dlp is not None:
                    dec_d.append(abs(lp[pos - first][cid].item() - dlp))
            # Greedy check on the continuation: was each SGLang greedy token HF's argmax too?
            g_agree, g_n, g_dis = 0, 0, []
            for j, cid in enumerate(cont):
                pos = len(ids) + j
                row = lp[pos - first]
                a = int(row.argmax())
                g_n += 1
                if a == cid:
                    g_agree += 1
                else:
                    g_dis.append({"j": j, "hf": a, "sgl": cid, "hf_margin": round(row[a].item() - row[cid].item(), 4)})
            out.update(
                tf=stats(tf_d),
                decode=stats(dec_d),
                top5=stats(top5_d),
                top1_agree=f"{top1_agree}/{top1_n}",
                top1_near_ties=ties[:20],
                top1_real_disagree=real_dis[:20],
                n_near_ties=len(ties),
                n_real_disagree=len(real_dis),
                top5_overlap_mean=statistics.fmean(overlap) if overlap else None,
                greedy_cont_agree=f"{g_agree}/{g_n}",
                greedy_cont_disagree=g_dis[:10],
            )
            all_tf += tf_d
            all_dec += dec_d
            all_top5 += top5_d
            del lp
            torch.cuda.empty_cache()
            log(
                f"{label} {rec['name']}: n={len(full)} tf={out['tf']} dec={out['decode']} top1={out['top1_agree']} "
                f"ties={len(ties)} real={len(real_dis)} greedy={out['greedy_cont_agree']} fwd={out['hf_forward_s']}s"
            )
        except Exception:  # noqa: BLE001
            out["exception"] = traceback.format_exc()
            log("exception", rec["name"], out["exception"][-1500:])
            torch.cuda.empty_cache()
        per.append(out)

    res["per_prompt"] = per
    res["overall"] = {
        "tf_prefill_path": stats(all_tf),
        "decode_path": stats(all_dec),
        "top5": stats(all_top5),
        "n_real_disagree": sum(p.get("n_real_disagree", 0) for p in per),
        "n_near_ties": sum(p.get("n_near_ties", 0) for p in per),
        "prompts_scored": sum(1 for p in per if "tf" in p and p["tf"]),
    }
    with open(os.path.join(OUT, f"parity_result_{label}.json"), "w") as f:
        json.dump(res, f, indent=1)
    log("OVERALL", label, json.dumps(res["overall"], indent=1))


if __name__ == "__main__":
    try:
        main([a.split("=", 1) for a in sys.argv[1:]])
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(4)
