"""Direct HTTP probe of the image's SGLang server, before olmo-eval runs.

Checks what olmo-eval's vllm_server provider will see on /v1/chat/completions: the
reasoning parser's split of ``reasoning_content`` and ``content``, whether ``</think>``
(id 248069) is among the generated ids exactly when the content is non-empty, and that a
generation cut at max_tokens inside its reasoning returns empty content. It also records
what /tokenize and /detokenize return, which decides whether olmo-eval's
``thinking_prefilled=auto`` lookup can work against this server.

usage: python probe_http.py OUT.json
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:30000"
MODEL = "Qwen/Qwen4-35B-A3B"
THINK_END_ID = 248069
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
# Two public AIME 2024 I problems (answers 204 and 25), with olmo-eval's AIME prompt suffix.
PROBLEMS = [
    (
        "Every morning Aya goes for a $9$-kilometer-long walk and stops at a coffee shop afterwards. "
        "When she walks at a constant speed of $s$ kilometers per hour, the walk takes her 4 hours, "
        "including $t$ minutes spent in the coffee shop. When she walks $s+2$ kilometers per hour, the "
        "walk takes her 2 hours and 24 minutes, including $t$ minutes spent in the coffee shop. Suppose "
        "Aya walks at $s+\\frac{1}{2}$ kilometers per hour. Find the number of minutes the walk takes "
        "her, including the $t$ minutes spent in the coffee shop.",
        "204",
    ),
    (
        "There exist real numbers $x$ and $y$, both greater than 1, such that "
        "$\\log_x\\left(y^x\\right)=\\log_y\\left(x^{4y}\\right)=10$. Find $xy$.",
        "25",
    ),
]


def post(path, payload, timeout=7200):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:2000]


def chat(question, n, max_tokens):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": question + SUFFIX}],
        "n": n,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "logprobs": True,
        "top_logprobs": 1,
        "return_token_ids": True,
    }
    t = time.time()
    status, resp = post("/v1/chat/completions", payload)
    elapsed = time.time() - t
    if status != 200:
        return {"status": status, "error": resp}
    out = []
    for ch in resp["choices"]:
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        ids = ch.get("token_ids")
        lp = (ch.get("logprobs") or {}).get("content") or []
        out.append(
            {
                "finish_reason": ch.get("finish_reason"),
                "n_token_ids": len(ids) if ids is not None else None,
                "n_logprob_tokens": len(lp),
                "think_end_in_ids": (THINK_END_ID in ids) if ids is not None else None,
                "think_end_in_logprob_tokens": any(x.get("token") == "</think>" for x in lp),
                "content_chars": len(content),
                "reasoning_chars": len(reasoning),
                "content_has_think_tag": "<think>" in content or "</think>" in content,
                "content_has_boxed": "\\boxed" in content,
                "content": content,
                "reasoning_head": reasoning[:1500],
                "reasoning_tail": reasoning[-1500:],
            }
        )
    return {"status": status, "elapsed_s": round(elapsed, 1), "usage": resp.get("usage"), "choices": out}


def main():
    result = {}
    # What olmo-eval's thinking_prefilled=auto lookup would get from this server.
    msgs = [{"role": "user", "content": PROBLEMS[1][0] + SUFFIX}]
    st, tok = post(
        "/tokenize", {"model": MODEL, "messages": msgs, "add_generation_prompt": True, "return_token_strs": True}
    )
    result["tokenize_messages"] = {"status": st, "keys": sorted(tok) if isinstance(tok, dict) else tok}
    if isinstance(tok, dict):
        tail = tok["tokens"][-16:]
        result["tokenize_messages"]["tail_ids"] = tail
        for skip in (True, False):
            st2, det = post("/detokenize", {"model": MODEL, "tokens": tail, "skip_special_tokens": skip})
            result[f"detokenize_tail_skip_{skip}"] = {"status": st2, "body": det}
        st3, det = post("/detokenize", {"model": MODEL, "tokens": tail})
        result["detokenize_tail_default"] = {"status": st3, "body": det}
    st, tok = post("/tokenize", {"model": MODEL, "prompt": "</think>", "add_special_tokens": False})
    result["tokenize_think_close"] = {"status": st, "body": tok}
    print(json.dumps({k: v for k, v in result.items()}, indent=1)[:3000], flush=True)

    # Full-budget draws, as the eval sends them.
    result["full"] = []
    for q, gold in PROBLEMS:
        r = chat(q, n=4, max_tokens=32768)
        r["gold"] = gold
        result["full"].append(r)
        print("full", gold, r.get("elapsed_s"), r.get("usage"), flush=True)
    # A budget far too small to finish reasoning: content must come back empty.
    result["truncated"] = chat(PROBLEMS[0][0], n=4, max_tokens=1024)

    checks = []
    for r in result["full"] + [result["truncated"]]:
        for c in r.get("choices", []):
            closed = c["think_end_in_ids"]
            checks.append(
                {
                    "finish": c["finish_reason"],
                    "closed_by_ids": closed,
                    "content_nonempty": c["content_chars"] > 0,
                    # Content without a closing tag among the ids would be trace text scored as an answer.
                    "consistent": closed is True or c["content_chars"] == 0,
                    "tag_leak": c["content_has_think_tag"],
                }
            )
    result["checks"] = checks
    result["all_consistent"] = all(c["consistent"] for c in checks)
    result["any_tag_leak"] = any(c["tag_leak"] for c in checks)
    for c in checks:
        print(c, flush=True)
    print("all_consistent", result["all_consistent"], "any_tag_leak", result["any_tag_leak"], flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
