# Math with LLM judge fallback (`nvidia/math-with-judge-v1`)

Symbolic grading with `MathVerifier` covers bare numerical and algebraic answers, but rejects valid equivalent answers for open-ended, conditional, or multi-clause math problems (for example `nvidia/Nemotron-RL-Math-v2`, where many references express parameterized families or equivalence conditions). The `nvidia/math-with-judge-v1` rubric adds a per-instance opt-in path that runs MILES's symbolic `MathVerifier` first and falls back to a symmetric LLM equivalence judge only on symbolic mismatches.

## Contract and provenance

The rubric ports NVIDIA-NeMo/Gym's `resources_servers/math_with_judge/app.py` and `nemo_gym/verification/judge.py` at commit `002793c92278e73869fbba9e1eac18ee3d6214aa`:

1. **Boxed extraction:** Strip `<think>...</think>` and `<thinking>...</thinking>` traces and extract the last complete balanced `\boxed{...}` span (ignoring any trailing unclosed `\boxed{`). Responses without a complete non-empty `\boxed{...}` return `0.0` without calling the symbolic grader or judge.
2. **Symbolic fast path:** Run MILES's subprocess-isolated `open_instruct.miles.rewards.math_verifier.BoxedLatexMathVerifier` (LaTeX-only extraction with default unit normalization, omitting prose-phrase expression extraction) on the same extracted `\boxed{...}` answer. When it scores `1.0`, return `1.0` immediately with zero judge calls.
3. **Symmetric equivalence judge fallback:** On symbolic mismatch (`0.0`), query the bound judge model with the pinned Arena-Hard-style system/user prompt in order `(expected_answer, extracted_answer)`.
   - If the forward verdict is `[[A!=B]]`, short-circuit and return `0.0` (1 judge call).
   - If the forward verdict is `[[A=B]]`, query the reversed order `(extracted_answer, expected_answer)` to guard against positional bias and return `1.0` iff both orders return `[[A=B]]` (2 judge calls).
4. **Failure handling:** Empty replies, replies without `[[A=B]]`/`[[A!=B]]`, truncated generations (`finish_reason != "stop"`), and transport errors follow MILES's judge failure policy (`status="judge_error"` -> excluded as ungraded during training rather than silently assigned zero reward).

## Per-instance metadata selection and judge binding

Selection is controlled per instance via `metadata.verifiers` and `verifiers.json`, leaving existing pure-symbolic `MathVerifier` rows unchanged. A `nvidia/math-with-judge-v1` binding accepts either a plain reference-answer string (paired with `metadata.judge_query`) or a structured `nemo_math_with_judge_v1` target emitted by `source_preparation.py`.

Reuse the existing `judges.general` `Qwen/Qwen3-32B` service without allocating an extra judge GPU:

```toml
[rubrics.math_with_judge]
profile = "nvidia/math-with-judge-v1"
max_response_tokens = 2048
temperature = 0.2

[judging.bindings.math_with_judge]
judge = "general"
rubric = "math_with_judge"
```

Keep `max_response_tokens = 2048` (matching MILES's other general-judge rubrics) and `temperature = 0.2` (the default for `nvidia/math-with-judge-v1` when omitted): `Qwen/Qwen3-32B` explains multi-step algebraic equivalence before emitting `[[A=B]]` / `[[A!=B]]`, smaller caps such as `256` truncate non-trivial derivations with `finish_reason = "length"`, and `temperature = 0.2` (paired with per-retry seed stepping) breaks rare greedy repetition loops on retry that would otherwise repeat identically at `temperature = 0.0`.

Replace `math_with_judge` with the verifier name exported in `verifiers.json` (Workbench namespaces verifier keys by contract hash). The startup probe verifies four controls — asserting score, verdict route, and judge call count (`symbolic match -> 1.0 / 0 calls`, `non-symbolic equivalent -> 1.0 / 2 calls`, `wrong boxed answer -> 0.0 / 1–2 calls`, `unboxed answer -> 0.0 / 0 calls`) — before training starts.

## Observability

Rollout logging aggregates per-batch `rollout/math_with_judge/*` diagnostics: `samples`, `symbolic_match_fraction`, `no_boxed_fraction`, `judge_called_fraction`, `judge_rescued_fraction`, `asymmetric_disagreement_fraction`, `judge_calls_mean`, and `judge_error_fraction`.

Upstream implementation: <https://github.com/NVIDIA-NeMo/Gym/blob/002793c92278e73869fbba9e1eac18ee3d6214aa/resources_servers/math_with_judge/app.py>.
