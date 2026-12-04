# Qwen4-35B-A3B on SGLang: smoke test and HF parity

Question: can `Qwen/Qwen4-35B-A3B` be served correctly with SGLang on one ai2/holmes B300, so it can
later be evaluated? Only a smoke test and a parity check were run, no eval suite. Checked 2026-12-04.

Verdict: **works, with caveats.** SGLang answers sensibly with thinking on. Its server chat template
matches `tokenizer.apply_chat_template` token for token (11/11 cases). Its logprobs are as close to
an fp32 Transformers reference as Transformers' own bf16 forward is (the bf16 floor). The caveats are
below; the one that matters most for evals is that this image defaults Qwen4 on Blackwell to an
**FP4 KV cache**.

## What ran

Image `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`
(tag `qwen4`, pushed 2026-12-04T02:08Z). Beaker pulled it from Docker Hub without problems. Nothing
was built or installed into the server's environment.

Read from the job log (`phase_a_env.json`):

| | |
|---|---|
| SGLang | `0.5.24.dev1+gcd1dc28`, `/sgl-workspace/sglang`, git HEAD `cd1dc2840977f9a39c731442f09fcee9cabd2225` ("dev snapshot", parent `5539a592` "base", both dated 2026-12-03). Neither is an upstream sgl-project/sglang commit (`5539a592` is not fetchable), so the image cannot be tied to PR #55182's head `b69214f3`. |
| torch | 2.14.1+cu130 (CUDA 13.0, driver 590.48.01) |
| transformers | 5.19.0 (server); the reference used 5.26.0 in a job-local `--target` dir |
| sglang-kernel / flashinfer / triton | 0.4.11 / 0.7.4 / 3.8.0 |
| Python | /opt/sglang/bin/python3, 3.12.16 |
| model | `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` |

The server was started the way a plain `python -m sglang.launch_server` would be. It used the reference
spec's flags where they exist (`--tp-size 1 --dtype bfloat16 --context-length 262144
--mem-fraction-static 0.8 --max-running-requests 256 --chunked-prefill-size 8192 --disable-radix-cache
--cuda-graph-backend-prefill disabled --disable-flashinfer-autotune --moe-runner-backend triton`), plus
the cookbook's `--trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4`. Run
`default1` kept SGLang's KV default; run `bf16kv` added `--kv-cache-dtype bfloat16`.

Files: `job.sh` (job body), `phase_a_sglang.py` (server, smoke, template check, SGLang logprobs),
`phase_b_hf.py` (Transformers forward on the same ids), `analyze.py` (offline read),
`make_job.py` (builds the spec), and `qwen4-smoke-*.yaml` (the submitted specs).

| experiment | what | outcome |
|---|---|---|
| qwen4-smoke-1 `01M8ZSPKETQZ20QFH6BARX0QMN` | phase A, default flags (FP4 KV) | phase A ok. Phase B failed: the image's python3 is a venv, so a `--system-site-packages` venv had no torch. |
| qwen4-smoke-2 `01M8ZVPKA94P558JR55HYAP0FP` | phase A with `--kv-cache-dtype bfloat16` | phase A ok. Phase B failed: transformers 5.26 tried to fetch Hub kernels offline; fixed with `USE_HUB_KERNELS=NO`. |
| qwen4-smoke-3 `01M8ZWW4AE16BP915BWQECQNAR` | phase B only: HF bf16 on both runs' ids | ok |
| qwen4-smoke-4 `01M8ZXRBX9XCB4V5ZDYRD71W0B` | phase B only: HF bf16 and fp32, per position | ok |

## Smoke (measured)

- Load: weight load took 245 s (job 1) and 186 s (job 2). From launch to `/health_generate` took
  552 s and 487 s, including CUDA-graph capture. The weights were already in the shared HF cache, and
  the snapshot check took 60 s.
- Answers with thinking on (T 1.0, top-p 0.95, top-k 20) were correct and well formed: 17*23 = 391,
  a palindrome function, Rayleigh scattering, and a Chinese history of the Great Wall.
  `reasoning_content` and `content` were split correctly.
- `reasoning_effort`: `off` gives no reasoning (template ends `<think></think>`); `low`, `high` and
  `xhigh` change the system line to "Reasoning effort is set to X." The top-level `reasoning_effort`
  request field also works.
- 30K-token needle: the hidden codename was found in both runs (29,556 prompt tokens).
- Rough speed: about 193 tok/s for one stream. With 32 concurrent streams at 1,024 tokens each, the
  total was about 1,350-1,380 tok/s. The image offloads the 20B n-gram (PLE) table to pinned host
  memory by default (`ple_offload_embedding=True`); this is unprofiled.

## Chat template (measured)

`/v1/chat/completions` with `return_prompt_token_ids` returned the same ids as
`tokenizer.apply_chat_template(..., tokenize=True)` (native `Qwen4Tokenizer`) in all 11 cases: the
README example with a literal `<think>`, default, a system turn, effort low/xhigh/off,
`enable_thinking=False`, multi-turn with and without `preserve_thinking`, tools, and Chinese. The ids
also equal the README's printed ids. Transformers 5.26's tokenizer gives the same ids as 5.19's
for all 20 parity prompts.

## Parity (measured)

There were 20 prompts: 15 short ones (zh, de and ko among them; multi-turn, thinking off, effort low),
two at about 3.8K tokens and two at about 29.5K tokens, prose and code, from the image's Python stdlib.
SGLang generated a greedy 64-token continuation per prompt, which exercises the decode path.
Prompt+continuation was then re-scored teacher-forced, which exercises the prefill path, over the
last 256 prompt tokens plus the continuation. Transformers 5.26
(`Qwen4MoeForConditionalGeneration`, sdpa, plain PyTorch GDN/conv, no Hub kernels) scored the same
ids in bf16 and fp32. The values are |logprob of the actual token − HF fp32| in nats:

| path vs HF fp32 | `bf16kv` mean / p99 | `default1` (FP4 KV) mean / p99 | HF bf16 (floor) mean / p99 |
|---|---|---|---|
| SGLang decode, continuation tokens (n=1218) | 0.053 / 0.64 | 0.055 / 0.69 | 0.043-0.046 / 0.61-0.64 |
| SGLang prefill, continuation tokens | 0.052 / 0.57 | 0.059 / 0.67 | same as above |
| SGLang prefill, prompt-tail tokens (n=1608) | 0.52 / 4.6 | 0.54 / 5.6 | 0.51-0.52 / 4.5-4.6 |

Greedy top-1 against fp32 argmax on continuation tokens:

| | agree | near-tie disagree (margin < 0.1) | real disagree |
|---|---|---|---|
| SGLang greedy, `bf16kv` | 1180 | 9 | 29 |
| SGLang greedy, `default1` | 1174 | 15 | 29 |
| HF bf16 | 1179-1183 | 10 | 25-29 |

Against HF bf16 directly (qwen4-smoke-3), SGLang decode differs by a mean of 0.054 nats and SGLang
prefill over the whole scored window by 0.33-0.34 nats.

Reading: SGLang's distance from fp32 is within about 0.01 nats of Transformers' own bf16 distance,
on every path and at every length (short, 4K, 30K). Its real top-1 disagreements also match bf16's.
The large prompt-tail numbers are this model's bf16 sensitivity on low-probability prompt tokens
(median about 0.17 nats), and HF bf16 shows it equally. They are not an SGLang defect. In this test,
FP4 KV was not measurably worse than bf16 KV, but a 64-token continuation cannot show error building
up over long generations.

## Caveats for evals

1. **FP4 KV cache by default.** The image logs "Use fp4_e4m3_block16 KV cache by default for Qwen4 on
   Blackwell" whenever `--kv-cache-dtype` is `auto`. For evals, pass `--kv-cache-dtype bfloat16`
   explicitly. This also applies to olmo-eval runs (for example
   `-o provider.kwargs.kv_cache_dtype=bfloat16`, untested).
2. **`</think>` is a special token.** Decoding with `skip_special_tokens=True` deletes `<think>` and
   `</think>`: the reasoning and the answer run together. This was checked with the tokenizer at the
   pinned revision. The HTTP server with `--reasoning-parser qwen4` handles it. Any path that decodes
   with the default must set `skip_special_tokens=False`.
3. **Text-then-encode differs from native ids** when user text contains a literal `<think>`. The
   other 19 prompts matched. The cause is that `apply_chat_template(tokenize=False)` followed by
   `encode()` turns the text into a control token, as the model's README warns.
4. Thinking is on by default (effort `high`, `preserve_thinking` on). Sampling defaults come from
   `generation_config.json` (T 1.0, top-p 0.95, top-k 20; the server uses `sampling_defaults=model`).

## Driving this image from olmo-eval (not done; inferred from olmo-eval source at cec0363, not 42ec92aa)

- olmo-eval's SGLang provider starts an inline `sglang.Engine`, not the HTTP server, so the
  `qwen4` reasoning parser is not used. Its `_format_prompt` renders `apply_chat_template(...,
  tokenize=False)` and passes text, which hits caveat 3. It does not set `skip_special_tokens`, so
  SGLang's default (True) probably strips `</think>` (caveat 2) before `strip_unclosed_thinking` or
  thinking parsing sees it. Both need olmo-eval changes or confirmed `-o` overrides.
- Install: the reference `GANTRY_INSTALL_CMD` runs `uv pip install -e '.[s3,sglang,beaker]'` into
  `/opt/venv`. Here Python is `/opt/sglang` and olmo-eval's `sglang` extra pins SGLang `3145136d`
  (torch 2.13), which would replace the image's build. A suite run would install olmo-eval without
  the `sglang` extra into `/opt/sglang`, constrained to the image's frozen versions. The pinned
  `olmo-sglang` plugin (`94ba0d5`) is only needed by Olmo profiles, and whether it works with this
  SGLang snapshot is unknown. Gantry would also need its `/gantry` dataset mount and a git checkout
  in this image, which has not been tried.
- Reference flags that olmo-eval passes worked here as server flags. `profile=generic` was not tested.

## Not verified

- Which upstream SGLang commit the image corresponds to.
- Behaviour beyond 64-token continuations, any eval accuracy, MTP/speculative decoding, tool-call
  parsing in a real call, multimodal input, and TP > 1.
- Whether FP4 KV hurts long generations.
- Whether the throughput numbers are good for this GPU.
- Everything in the olmo-eval section.
