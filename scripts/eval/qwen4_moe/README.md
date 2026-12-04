# Qwen4-35B-A3B on SGLang: feasibility check (stopped before launch)

Goal: smoke-test `Qwen/Qwen4-35B-A3B` on SGLang on one ai2/holmes B300 and check
parity against Hugging Face Transformers, installing SGLang at job start on top
of the olmo-eval SGLang image `01M632ZP67Y4WMV060J74FSC3R`. The stop condition
set for the task was: if the SGLang build that supports the model needs a
different torch/CUDA than that image, stop and report. It does, so no job was
submitted and no job YAML or parity script is committed here.

Checked 2026-12-04 (UTC).

## Model

- HF revision: `849378c8db0d4537b7c6731738147378729d8920` (main, 2026-12-04T04:11Z;
  the repo had 10 commits in the 12 hours before, tokenizer and chat template
  included, so pin it).
- `model_type: qwen4_moe`, architecture `Qwen4MoeForConditionalGeneration`,
  `transformers_version: 5.26.0.dev0`. `transformers` 5.26.0 (released on PyPI)
  contains `models/qwen4_moe`.
- Tokenizer: native `Qwen4Tokenizer` (tiktoken, `trust_remote_code=True`); a Jinja
  template under `tokenizer-compat/` is for compatibility only and can give
  different token ids for the same text.
- Thinking is on by default: `reasoning_effort="high"`, `preserve_thinking=True`.
  Levels `xhigh`, `high`, `low`, `off`. The default system turn is
  `Reasoning effort is set to high.`; the generation prompt ends in `<think>`.
- `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20.

## SGLang

- No SGLang release supports it. The SGLang cookbook says to install from a PR
  branch: sgl-project/sglang#55182 "[Feat] model: Qwen4 day-0 support" (open),
  head `b69214f35e86050e9e7663fefb0836c2b630b323` on 2026-12-04. It maps
  `qwen4_moe` to its own `qwen4_exp` model/config and adds the `qwen4` reasoning
  and tool-call parsers, so serving needs `--trust-remote-code` and
  `--reasoning-parser qwen4`.
- Its `python/pyproject.toml` pins `torch==2.14.1`, `sglang-kernel==0.4.11`,
  `flashinfer_python[cu13]==0.7.4`, `transformers==5.19.0` (SGLang main
  `5b777f84` pins the same torch).

## Why it stopped

| | image `01M632ZP67Y4WMV060J74FSC3R` (olmo-eval SGLang pin `3145136d`) | PR #55182 head |
|---|---|---|
| torch | 2.13.0+cu130 (job log) | 2.14.1 |
| sglang-kernel | 0.4.6.post1 | 0.4.11 |
| flashinfer | 0.6.17 | 0.7.4 |
| transformers | 5.12.1 | 5.19.0 |

The reference install command constrains torch and `nvidia-*` to the image's
versions, so the PR cannot resolve on it. Installing it unconstrained would
replace torch and the CUDA wheels at job start, which is the change the task
excluded.

## Options (for the owner to choose)

1. Use the SGLang-published image `lmsysorg/sglang:qwen4` as the Beaker image,
   pinned by digest (`sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`,
   pushed 2026-12-04T02:08Z). Nothing is built here, but olmo-eval would then
   install into a different base, and which SGLang commit it holds has not been
   checked.
2. Allow a job-start install that upgrades torch to 2.14.1 (plus sglang-kernel,
   flashinfer) on top of the current image.
3. Wait for an SGLang release with Qwen4 and an olmo-eval image built on it.
