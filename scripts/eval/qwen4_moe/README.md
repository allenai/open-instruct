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
| qwen4-smoke-5 `01M8ZZ76H73HQ214TXQ2QHFD38` | HTTP eval path: image server + olmo-eval client, AIME 2025 | ok, see "olmo-eval over HTTP" |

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

## Driving this image with olmo-eval's inline SGLang provider (not done; superseded by the HTTP path below)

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

## olmo-eval over HTTP (qwen4-smoke-5, measured)

Files: `eval_job.sh` (job body), `probe_http.py` (direct HTTP checks), `summarize_eval.py`,
`make_eval_job.py`, `qwen4-smoke-5.yaml`.

**Setup.** The image's own server, unchanged (`pip freeze` of `/opt/sglang` is identical before and
after the job):

```
python3 -m sglang.launch_server --model-path <snapshot 849378c8> --trust-remote-code \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --tp-size 1 --dtype bfloat16 \
  --context-length 262144 --mem-fraction-static 0.8 --max-running-requests 256 \
  --chunked-prefill-size 8192 --disable-radix-cache --host 127.0.0.1 --port 30000 \
  --served-model-name Qwen/Qwen4-35B-A3B --log-level info --cuda-graph-backend-prefill disabled \
  --disable-flashinfer-autotune --moe-runner-backend triton --kv-cache-dtype bfloat16 \
  --sampling-defaults openai
```

`--sampling-defaults openai` is the one flag beyond the smoke runs. Without it the chat endpoint fills
fields a request leaves out from `generation_config.json`, which adds top-k 20. olmo-eval's HTTP
provider does not send top-k, while its inline SGLang provider, which the peers ran on, sends top-k -1.
With the flag, the server log has no "default chat sampling params" line.

olmo-eval-internal `42ec92aace54cc988145fcc2b68fda742f7e5421` (the requested revision) is installed with
the `clients` extra only. It goes into a uv venv built from the image's base interpreter, which has
no torch. uv itself is in a `--target` directory. The install took about 20 s. No olmo-eval code was
changed, and no patch was applied.

```
olmo-eval run --no-upload -m Qwen/Qwen4-35B-A3B -O /results/oe --harness default \
  -o provider.kind=vllm_server -o provider.base_url=http://127.0.0.1:30000/v1 \
  -o provider.max_concurrency=64 \
  -t aime_2025:pass_at_32_v2_t10_32k -o thinking_prefilled=false
```

**Why `thinking_prefilled=false`.** The v2 spec sets `thinking_prefilled=auto`. Against an HTTP server,
auto asks `/tokenize` and `/detokenize` whether the prompt ends in `<think>`. It reads `/detokenize`'s
`prompt` field and the `token_strs` from `/tokenize`, which are vLLM's response shapes. This SGLang
returns `{"text": ...}`, skips special tokens by default (so `<think>` disappears) and has no
`token_strs`; `probe.json` records all of this. As a result, every output is recorded with an unknown
trace state and the task scores nothing (`ScoringIncompleteError`; reproduced against a stand-in
server). There is a second gap: the image's server ignored `return_token_ids` (no `token_ids` on any
choice), so an unclosed single-token `</think>` would still be "unknown".

Override `false` means the scored text is taken as the answer unless it holds think tags itself. That
holds here because the server's reasoning parser does the split, so `content` carries only the text
after `</think>`. A trace cut off at max_tokens comes back with empty `content` and is scored as no
answer, which is what v2 intends. Override `false` is the right setting for an HTTP server with a
reasoning parser. It is not right for a raw-text provider.

**Checks on real outputs.**
- Probe: 12 draws, two AIME 2024 problems at 32,768 tokens plus 4 at 1,024 tokens. Every draw with
  non-empty `content` had `</think>` among its logprob tokens. No `content` held a think tag. The one
  draw that hit 1,024 tokens had closed its trace, and its `content` is the start of a worked solution
  that was cut off. Reasoning traces are short (300-1,600 chars), and `content` is a full written
  solution of about 1,000 chars.
- Eval: no scored text holds `<think>` or `</think>` (0/960). All 74 empty texts finished on `length`
  (trace never closed). 6 `length` draws have text: a closed trace and a truncated answer.
  Sampled transcripts open with "## Setting Up", followed by a derivation and `\boxed{}`. Phrases such
  as "I need to" or "let me" (18 draws) are part of those written solutions, not leaked reasoning.
- Oddity, unexplained: two draws on native_id 103 used all 32,768 tokens but returned only 142 and 170
  chars of `content`. The rest went to `reasoning_content`, which olmo-eval does not keep, or decoded to
  nothing. Both are scored wrong, as they would be on any path.

**Result** (`aime_2025:pass_at_32_v2_t10_32k`, 30 items x 32 draws, T 1.0, top-p 0.95, 32,768 tokens):

| | Qwen4-35B-A3B (HTTP, this run) | Qwen3.6-35B-A3B peer (inline SGLang, ledger H291) |
|---|---|---|
| pass@1 (draw mean) | **0.876** | 0.543 |
| cap-hit@32768 | **0.083** (80/960) | 0.456 |
| pass@32 | 0.967 | |
| peer at 65,536 tokens | | 0.880 (cap-hit 0.097) |

Per item, 3 items account for 73 of the 80 cap-hits (32, 21 and 20 of 32 draws). Generated tokens:
mean 8,927 per draw, 8.57 M in total. Wall time: olmo-eval 1,441 s; server launch to ready 519 s;
about 33 min from job start to results (job `01M8ZZ76QB54QDY7Q14SA6W6VT`). Decode throughput ran at
about 6,400 tok/s (median) and up to 11,700 tok/s, with 256 requests running and KV usage at most about
46%. A higher `--max-running-requests` would probably be faster but has not been tried.

The peer comparison is a sanity check, not a controlled one. The provider path differs (inline Engine
vs HTTP and reasoning parser), and so does the model. Qwen4's score at 32K is close to Qwen3.6's at
65K, and its cap-hit is far lower. That fits a model that reasons more briefly, which the probe's
short traces also suggest.

## Full Test suite (posttrain:small:test:v2, 29 entries) over this path: what it would need

Estimated from the peer's item counts and cap-hit rates and this run's throughput; not run.

- Generation: about 27.5K prompts plus LiveCodeBench hidden (443 x 10 draws) and AIME 2026 (30 x 32).
  That is roughly 150-200 M generated tokens, or about 6-9 h on one B300 at 6-8K tok/s. Two or three
  1-GPU jobs splitting the suite would each take about 3 h.
- Every v2 task needs the same `-o thinking_prefilled=false` after it, because all v2 specs use `auto`.
- **The three `*_judge_thinking` safety rows would score wrongly as specified.** These are DAN,
  WildJailbreak and StrongREJECT. Their answer extractor (`extract_think_answer_only`) gives the judge
  an empty string whenever the text has no `</think>`. Here the server has already removed the trace,
  so the text never has one, and every output would be judged on nothing. The extractor is a callable,
  not an `-o` field. Over HTTP, use the plain `wg_judge` / `sr_judge` variants instead, with the
  sampling set by override (`-o temperature=1.0 -o top_p=0.95 -o max_tokens=32768`). Their extractor
  passes text without `</think>` through unchanged, and a capped trace still reaches them as empty
  `content`. This is untested and would be stored under a different spec name. The other route is a
  patch.
- Will not work as is:
  - **Five API-judged tasks** need `OPENAI_API_KEY`, and no `kevinfarhat_*` secret holds one (the
    workspace has only HF_TOKEN, HF_TOKEN_fg, BEAKER_TOKEN and WANDB_API_KEY). The tasks are
    omniscience (gpt-4o-mini), arena_hard_v2 hard_prompt and creative_writing (gpt-4.1), HLE and
    FrontierScience olympiad/research.
  - **Local-judge safety tasks** need their own judge models:
    - DAN and WildJailbreak use `wg_judge` (allenai/wildguard). StrongREJECT uses `sr_judge` (gemma-2b
      with a LoRA).
    - The suite starts these as managed vLLM servers, and the client venv has no vLLM or torch.
    - Options: serve them from this image's SGLang on a second GPU and point
      `auxiliary_providers.*.base_url` at them (untested; LoRA serving untested), or install vLLM in a
      separate venv (torch would then live there, not in the server env).
  - **LiveCodeBench hidden** scores in a sandbox (the `sandbox` extra, swe-rex with podman; the peer
    jobs created `/dev/net/tun` and used registry mirrors). This image has none of that.
- Alternative for those: generate here, then score in the standard olmo-eval image from the saved
  predictions (olmo-eval has a `replay` provider). Untested.
- Works as is, by the same mechanism as AIME (exact-match or rule scoring, no judge): MMLU-Pro (14
  subjects), ZebraLogic, AIME 2026, WMDP and BBQ.

## Not verified (HTTP path)

- Any eval other than AIME 2025. The other v2 tasks' parsers have not been checked against
  content-only text.
- The safety-row workaround (plain `wg_judge` / `sr_judge` variants with sampling overrides).
- The two capped draws with short content: whether the missing text went to `reasoning_content`.
- Judge, sandbox and replay routes, and the full-suite time estimate.
- Scores at a 65K budget, and whether a higher `--max-running-requests` is faster.

## Not verified (smoke/parity)

- Which upstream SGLang commit the image corresponds to.
- Behaviour beyond 64-token continuations, any eval accuracy, MTP/speculative decoding, tool-call
  parsing in a real call, multimodal input, and TP > 1.
- Whether FP4 KV hurts long generations.
- Whether the throughput numbers are good for this GPU.
- Everything in the olmo-eval section.
