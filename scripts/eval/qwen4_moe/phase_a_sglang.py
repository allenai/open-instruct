"""Phase A (runs in the lmsysorg/sglang:qwen4 image's own Python): smoke test + SGLang side of parity.

Downloads Qwen/Qwen4-35B-A3B at a pinned revision, starts `python -m sglang.launch_server`
with reference-like flags, then:
  * records the environment (SGLang commit, torch/transformers/kernel versions),
  * runs a few thinking-on chat prompts and a rough throughput probe,
  * checks the server-rendered chat template against tokenizer.apply_chat_template,
  * for ~20 fixed prompts, greedily generates a 64-token continuation (decode-path logprobs)
    and re-scores prompt tail + continuation teacher-forced (prefill-path logprobs, top-5).
Everything goes to /results; phase B scores the same token ids with Transformers.
"""

import concurrent.futures as cf
import json
import os
import subprocess
import sys
import sysconfig
import threading
import time
import traceback
import urllib.error
import urllib.request
from pydoc_data.topics import topics  # stdlib prose, deterministic for the image

import sglang
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = "Qwen/Qwen4-35B-A3B"
REV = os.environ.get("QWEN4_REV", "849378c8db0d4537b7c6731738147378729d8920")
OUT = os.environ.get("RESULTS_DIR", "/results")
PORT = 30000
BASE = f"http://127.0.0.1:{PORT}"
SERVED = REPO
CONT_TOKENS = 64
TAIL_TOKENS = 256

# README-tokenizer.md: expected ids for this message with reasoning_effort=high (native tokenizer).
README_MSG = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
README_IDS = [
    248045,
    8678,
    198,
    24342,
    286,
    4879,
    369,
    716,
    310,
    1496,
    13,
    248046,
    198,
    248045,
    846,
    198,
    7734,
    264,
    12654,
    709,
    310,
    10562,
    1330,
    10300,
    10278,
    11140,
    13,
    361,
    26003,
    29,
    248046,
    198,
    248045,
    74455,
    198,
    248068,
]


def log(*a):
    print("[phaseA]", *a, flush=True)


def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def http(path, payload=None, timeout=3600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, json.loads(body) if body.strip().startswith((b"{", b"[")) else body.decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def env_info():
    info = {"python": sys.version}
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True)
        pk = {p["name"].lower(): p["version"] for p in json.loads(out.stdout)}
        keep = [
            "sglang",
            "sglang-kernel",
            "sgl-kernel",
            "torch",
            "transformers",
            "tokenizers",
            "flashinfer-python",
            "flashinfer-cubin",
            "flashinfer-jit-cache",
            "triton",
            "flash-linear-attention",
            "fla-core",
            "causal-conv1d",
            "huggingface-hub",
            "tiktoken",
            "xgrammar",
            "nvidia-cuda-runtime",
            "nvidia-cudnn-cu13",
            "kernels",
            "deep-gemm",
            "sgl-deep-gemm",
        ]
        info["packages"] = {k: pk[k] for k in keep if k in pk}
        info["all_packages_count"] = len(pk)
    except Exception as e:  # noqa: BLE001
        info["packages_error"] = repr(e)
    try:
        info["sglang_version"] = getattr(sglang, "__version__", None)
        info["sglang_file"] = sglang.__file__
        d = os.path.dirname(sglang.__file__)
        for _ in range(4):
            r = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True)
            if r.returncode == 0:
                info["sglang_git_head"] = r.stdout.strip()
                info["sglang_git_dir"] = d
                r2 = subprocess.run(
                    ["git", "-C", d, "log", "-3", "--format=%H %ci %s"], capture_output=True, text=True
                )
                info["sglang_git_log"] = r2.stdout.strip()
                r3 = subprocess.run(
                    ["git", "-C", d, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
                )
                info["sglang_git_dirty_files"] = r3.stdout.strip().splitlines()[:50]
                break
            d = os.path.dirname(d)
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        info["sglang_error"] = repr(e)
    return info


def pump(proc, path):
    with open(path, "w") as f:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            sys.stdout.write("[srv] " + line)
            sys.stdout.flush()


def start_server(model_path, flags):
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model_path] + flags
    log("launch:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    threading.Thread(target=pump, args=(proc, os.path.join(OUT, "server.log")), daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 3600:
        if proc.poll() is not None:
            return proc, None
        try:
            st, _ = http("/health_generate", timeout=60)
            if st == 200:
                return proc, time.time() - t0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return proc, None


def stop_server(proc):
    if proc and proc.poll() is None:
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=120)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)


def chat(messages, **kw):
    payload = {"model": SERVED, "messages": messages}
    payload.update(kw)
    t = time.time()
    st, r = http("/v1/chat/completions", payload)
    return st, r, time.time() - t


def build_long_texts(tok):
    prose = "\n\n".join(topics[k] for k in sorted(topics))
    std = sysconfig.get_paths()["stdlib"]
    code = ""
    for m in [
        "argparse.py",
        "textwrap.py",
        "json/decoder.py",
        "json/encoder.py",
        "heapq.py",
        "bisect.py",
        "fractions.py",
        "statistics.py",
        "functools.py",
        "dataclasses.py",
        "enum.py",
        "pathlib/_local.py",
        "pathlib.py",
        "shlex.py",
        "string.py",
        "difflib.py",
        "calendar.py",
        "csv.py",
        "random.py",
    ]:
        p = os.path.join(std, m)
        if os.path.exists(p):
            with open(p) as f:
                code += f"\n# ===== file: {m} =====\n" + f.read()
    ptoks = tok.encode(prose, add_special_tokens=False)
    ctoks = tok.encode(code, add_special_tokens=False)
    return ptoks, ctoks


def cut(tok, toks, n):
    return tok.decode(toks[:n])


def parity_prompts(tok):
    ptoks, ctoks = build_long_texts(tok)
    log("long-text source tokens: prose", len(ptoks), "code", len(ctoks))
    needle = "\n\nIMPORTANT NOTE: The secret project codename is BLUE HERON 7429.\n\n"
    p4 = cut(tok, ptoks, 3800)
    p30 = cut(tok, ptoks, 14500) + needle + tok.decode(ptoks[14500:29500])
    c4 = cut(tok, ctoks, 3800)
    c30 = cut(tok, ctoks, 29500)
    P = []

    def add(name, messages, **kwargs):
        P.append({"name": name, "messages": messages, "kwargs": kwargs})

    u = lambda s: [{"role": "user", "content": s}]  # noqa: E731
    add("math_short", u("What is 17 * 23? Show the calculation briefly."))
    add("code_short", u("Write a Python function that returns the n-th Fibonacci number iteratively."))
    add("fact_short", u("Name the three largest planets in the Solar System, in order of size."))
    add("reason_short", u("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Explain."))
    add("sky", u("Explain in two sentences why the sky is blue."))
    add("haiku", u("Write a haiku about autumn rain."))
    add("json", u('Return a JSON object with keys "city" and "country" for the capital of Japan.'))
    add("sql", u("Write a SQL query that returns the 5 most recent orders from a table `orders(id, created_at)`."))
    add("zh", u("请用中文简要介绍一下长城的历史。"))
    add("de", u("Erkläre kurz auf Deutsch, was Photosynthese ist."))
    add("ko", u("한국어로 서울의 유명한 관광지 세 곳을 알려 주세요."))
    add(
        "system_prompt",
        [
            {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
            {"role": "user", "content": "What does a compiler do?"},
        ],
    )
    add(
        "multi_turn",
        [
            {"role": "user", "content": "Pick a random prime number below 50."},
            {"role": "assistant", "content": "I pick 37.", "reasoning_content": "Primes below 50 include 37."},
            {"role": "user", "content": "Now double it and tell me if the result is prime."},
        ],
    )
    add("thinking_off", u("Give me a one-line definition of entropy."), reasoning_effort="off")
    add("effort_low", u("What is the capital of Australia?"), reasoning_effort="low")
    add("prose_4k", u(p4 + "\n\nSummarize, in three bullet points, the main topics covered in the text above."))
    add("code_4k", u("```python\n" + c4 + "\n```\n\nWhat does the first class defined in this code do?"))
    add("prose_30k_needle", u(p30 + "\n\nWhat is the secret project codename mentioned in the text above?"))
    add("code_30k", u("```python\n" + c30 + "\n```\n\nList the names of the files included above."))
    add("readme_think_literal", README_MSG)
    return P


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"repo": REPO, "revision": REV}
    info = env_info()
    log("env:", json.dumps(info, indent=1))
    summary["env"] = info
    save("phase_a_env.json", info)

    t = time.time()
    path = snapshot_download(REPO, revision=REV)
    summary["download_s"] = round(time.time() - t, 1)
    summary["snapshot_path"] = path
    log("snapshot", path, "in", summary["download_s"], "s")

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    summary["tokenizer_class"] = type(tok).__name__

    help_txt = subprocess.run(
        [sys.executable, "-m", "sglang.launch_server", "--help"], capture_output=True, text=True
    ).stdout
    base = [
        "--trust-remote-code",
        "--reasoning-parser",
        "qwen4",
        "--tool-call-parser",
        "qwen4",
        "--tp-size",
        "1",
        "--dtype",
        "bfloat16",
        "--context-length",
        "262144",
        "--mem-fraction-static",
        "0.8",
        "--max-running-requests",
        "256",
        "--chunked-prefill-size",
        "8192",
        "--disable-radix-cache",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--served-model-name",
        SERVED,
        "--log-level",
        "info",
    ]
    optional = [
        ["--cuda-graph-backend-prefill", "disabled"],
        ["--disable-flashinfer-autotune"],
        ["--moe-runner-backend", "triton"],
    ]
    flags = [x for x in base] + os.environ.get("SGLANG_EXTRA_FLAGS", "").split()
    dropped = []
    for opt in optional:
        if opt[0] in help_txt:
            flags += opt
        else:
            dropped.append(opt[0])
    summary["flags"] = flags
    summary["flags_dropped_not_in_help"] = dropped
    proc, load_s = start_server(path, flags)
    if load_s is None:
        log("server failed with reference-like flags; retrying with the cookbook minimum")
        stop_server(proc)
        summary["first_attempt_failed"] = True
        flags = [
            "--trust-remote-code",
            "--reasoning-parser",
            "qwen4",
            "--tp-size",
            "1",
            "--context-length",
            "262144",
            "--disable-radix-cache",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--served-model-name",
            SERVED,
            "--log-level",
            "info",
        ] + os.environ.get("SGLANG_EXTRA_FLAGS", "").split()
        summary["flags"] = flags
        proc, load_s = start_server(path, flags)
    if load_s is None:
        summary["server_up"] = False
        save("phase_a_summary.json", summary)
        stop_server(proc)
        log("SERVER DID NOT START")
        sys.exit(3)
    summary["server_up"] = True
    summary["server_ready_s"] = round(load_s, 1)
    log("server ready in", summary["server_ready_s"], "s")
    st, mi = http("/get_server_info", timeout=60)
    if st == 200:
        save("server_info.json", mi)

    # ---- smoke: thinking on (default), recommended thinking sampling ----
    smoke = []
    samp = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 16384}
    smoke_prompts = [
        ("math", [{"role": "user", "content": "What is 17 * 23? Answer briefly."}], {}),
        (
            "code",
            [
                {
                    "role": "user",
                    "content": "Write a Python function that checks whether a string is a "
                    "palindrome, ignoring case and punctuation.",
                }
            ],
            {},
        ),
        ("sky", [{"role": "user", "content": "Explain in two sentences why the sky is blue."}], {}),
        ("zh", [{"role": "user", "content": "用中文简要介绍一下长城的历史。"}], {}),
        (
            "effort_low",
            [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            {"chat_template_kwargs": {"reasoning_effort": "low"}},
        ),
        (
            "effort_off",
            [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            {"chat_template_kwargs": {"reasoning_effort": "off"}},
        ),
        (
            "effort_xhigh",
            [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        ),
        (
            "toplevel_effort_low",
            [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            {"reasoning_effort": "low"},
        ),
    ]
    for name, msgs, extra in smoke_prompts:
        try:
            st, r, dt = chat(msgs, **samp, **extra)
            rec = {"name": name, "status": st, "elapsed_s": round(dt, 2), "extra": extra}
            if st == 200:
                ch = r["choices"][0]
                m = ch["message"]
                rec.update(
                    finish=ch.get("finish_reason"),
                    usage=r.get("usage"),
                    reasoning=(m.get("reasoning_content") or ""),
                    content=m.get("content"),
                    tok_per_s=round(r["usage"]["completion_tokens"] / dt, 1),
                )
            else:
                rec["error"] = str(r)[:2000]
            smoke.append(rec)
            log(f"SMOKE {name}: status={st} {dt:.1f}s usage={rec.get('usage')}")
            log(f"  reasoning[:600]={rec.get('reasoning', '')[:600]!r}")
            log(f"  content[:1200]={str(rec.get('content'))[:1200]!r}")
        except Exception:  # noqa: BLE001
            smoke.append({"name": name, "exception": traceback.format_exc()})
    save("smoke.json", smoke)

    # ---- rough throughput: single stream and 32 concurrent, fixed 1024 output tokens ----
    tp = {}
    try:
        msgs = [{"role": "user", "content": "Write a long story about a lighthouse keeper."}]
        st, r, dt = chat(msgs, temperature=1.0, top_p=0.95, top_k=20, max_tokens=1024, ignore_eos=True)
        tp["single_stream_tok_s"] = round(r["usage"]["completion_tokens"] / dt, 1) if st == 200 else str(r)[:500]
        t = time.time()
        with cf.ThreadPoolExecutor(32) as ex:
            rs = list(
                ex.map(
                    lambda i: chat(
                        msgs, temperature=1.0, top_p=0.95, top_k=20, max_tokens=1024, ignore_eos=True, seed=i
                    ),
                    range(32),
                )
            )
        dt = time.time() - t
        ntok = sum(x[1]["usage"]["completion_tokens"] for x in rs if x[0] == 200)
        tp["concurrent32_total_tok_s"] = round(ntok / dt, 1)
        tp["concurrent32_ok"] = sum(x[0] == 200 for x in rs)
    except Exception:  # noqa: BLE001
        tp["exception"] = traceback.format_exc()
    summary["throughput"] = tp
    log("THROUGHPUT", tp)

    # ---- chat template: server render vs tokenizer.apply_chat_template ----
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }
    ]
    cases = [
        ("readme_think_literal", README_MSG, {}, None),
        ("default", [{"role": "user", "content": "Hello!"}], {}, None),
        ("system", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], {}, None),
        ("effort_low", [{"role": "user", "content": "Hello!"}], {"reasoning_effort": "low"}, None),
        ("effort_xhigh", [{"role": "user", "content": "Hello!"}], {"reasoning_effort": "xhigh"}, None),
        ("effort_off", [{"role": "user", "content": "Hello!"}], {"reasoning_effort": "off"}, None),
        ("enable_thinking_false", [{"role": "user", "content": "Hello!"}], {"enable_thinking": False}, None),
        (
            "multi_turn_reasoning",
            [
                {"role": "user", "content": "Pick a prime."},
                {"role": "assistant", "content": "37.", "reasoning_content": "37 is prime."},
                {"role": "user", "content": "Double it."},
            ],
            {},
            None,
        ),
        (
            "multi_turn_no_preserve",
            [
                {"role": "user", "content": "Pick a prime."},
                {"role": "assistant", "content": "37.", "reasoning_content": "37 is prime."},
                {"role": "user", "content": "Double it."},
            ],
            {"preserve_thinking": False},
            None,
        ),
        ("tools", [{"role": "user", "content": "Weather in Paris?"}], {}, tools),
        ("zh", [{"role": "user", "content": "请用中文简要介绍一下长城的历史。"}], {}, None),
    ]
    tmpl = []
    for name, msgs, kw, tl in cases:
        rec = {"name": name, "kwargs": kw}
        try:
            payload = {"max_tokens": 1, "temperature": 0, "return_prompt_token_ids": True}
            if kw:
                payload["chat_template_kwargs"] = kw
            if tl:
                payload["tools"] = tl
            st, r, _ = chat(msgs, **payload)
            srv = None
            if st == 200:
                ch = r["choices"][0]
                srv = ch.get("prompt_token_ids") or r.get("prompt_token_ids")
            else:
                rec["server_error"] = str(r)[:1000]
            local = tok.apply_chat_template(
                msgs, tools=tl, add_generation_prompt=True, tokenize=True, return_dict=True, **kw
            )["input_ids"]
            local = list(local[0]) if local and isinstance(local[0], list) else list(local)
            rec.update(
                server_ids=srv,
                local_ids=local,
                equal=(srv == local) if srv is not None else None,
                local_text=tok.decode(local),
            )
            if name == "readme_think_literal":
                rec["local_equals_readme"] = local == README_IDS
            if srv is not None and srv != local:
                k = next((i for i, (a, b) in enumerate(zip(srv, local)) if a != b), min(len(srv), len(local)))
                rec["first_diff"] = k
                rec["server_text"] = tok.decode(srv)
        except Exception:  # noqa: BLE001
            rec["exception"] = traceback.format_exc()
        tmpl.append(rec)
        log(
            f"TEMPLATE {name}: equal={rec.get('equal')} readme={rec.get('local_equals_readme')} "
            f"first_diff={rec.get('first_diff')} err={rec.get('server_error') or rec.get('exception', '')[:300]}"
        )
    save("template_check.json", tmpl)

    # ---- parity: SGLang decode-path + teacher-forced prefill-path logprobs ----
    prompts = parity_prompts(tok)
    par = []
    for p in prompts:
        rec = {"name": p["name"], "kwargs": p["kwargs"], "messages": p["messages"]}
        try:
            ids = tok.apply_chat_template(
                p["messages"], add_generation_prompt=True, tokenize=True, return_dict=True, **p["kwargs"]
            )["input_ids"]
            ids = list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
            rec["prompt_ids"] = ids
            st, g = http(
                "/generate",
                {
                    "input_ids": ids,
                    "sampling_params": {"temperature": 0, "max_new_tokens": CONT_TOKENS},
                    "return_logprob": True,
                    "top_logprobs_num": 5,
                },
            )
            if st != 200:
                rec["gen_error"] = str(g)[:2000]
                par.append(rec)
                continue
            mi = g["meta_info"]
            out = mi["output_token_logprobs"]
            cont = [x[1] for x in out]
            rec["cont_ids"] = cont
            rec["cont_text"] = g.get("text")
            rec["decode_lp"] = [x[0] for x in out]
            rec["decode_top5"] = [[[y[0], y[1]] for y in (t or [])] for t in mi.get("output_top_logprobs", [])]
            full = ids + cont
            S = max(1, len(ids) - TAIL_TOKENS)
            rec["S"] = S
            t = time.time()
            st, g2 = http(
                "/generate",
                {
                    "input_ids": full,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                    "return_logprob": True,
                    "logprob_start_len": S,
                    "top_logprobs_num": 5,
                },
            )
            rec["tf_elapsed_s"] = round(time.time() - t, 2)
            if st != 200:
                rec["tf_error"] = str(g2)[:2000]
                par.append(rec)
                continue
            mi2 = g2["meta_info"]
            itl = mi2["input_token_logprobs"]
            itop = mi2.get("input_top_logprobs", [])
            # Align: entry k scores full[pos0 + k]; find pos0 from returned token ids.
            tl_ids = [x[1] for x in itl]
            pos0 = None
            for cand in (S, S + 1, S - 1):
                if full[cand : cand + len(tl_ids)] == tl_ids:
                    pos0 = cand
                    break
            rec["tf_pos0"] = pos0
            rec["tf_lp"] = [x[0] for x in itl]
            rec["tf_top5"] = [[[y[0], y[1]] for y in (t or [])] for t in itop]
            log(
                f"PARITY-A {p['name']}: prompt={len(ids)} cont={len(cont)} S={S} pos0={pos0} "
                f"n_tf={len(itl)} tf {rec['tf_elapsed_s']}s text={str(g.get('text'))[:160]!r}"
            )
        except Exception:  # noqa: BLE001
            rec["exception"] = traceback.format_exc()
            log("PARITY-A exception", p["name"], rec["exception"][-800:])
        par.append(rec)
    save("sglang_parity.json", par)

    # ---- long-context smoke: does it find the needle when allowed to think? ----
    try:
        nd = next(p for p in prompts if p["name"] == "prose_30k_needle")
        st, r, dt = chat(nd["messages"], temperature=1.0, top_p=0.95, top_k=20, max_tokens=8192)
        if st == 200:
            m = r["choices"][0]["message"]
            summary["needle_30k"] = {
                "content": m.get("content"),
                "usage": r.get("usage"),
                "elapsed_s": round(dt, 1),
                "found": "BLUE HERON 7429" in str(m.get("content")),
            }
        else:
            summary["needle_30k"] = {"status": st, "error": str(r)[:1000]}
        log("NEEDLE", summary["needle_30k"])
    except Exception:  # noqa: BLE001
        summary["needle_30k"] = {"exception": traceback.format_exc()}

    save("phase_a_summary.json", summary)
    stop_server(proc)
    log("phase A done")


if __name__ == "__main__":
    main()
