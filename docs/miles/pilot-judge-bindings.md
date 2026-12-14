# Judge bindings for boxed QA and per-criterion instruction following

The Tagliere v13 OpenQA and science QA pilots judged the final boxed answer against a
reference. The MultiChallenge and InverseIFEval pilots judged each criterion separately
and required every verdict to match its expected polarity. These opt-in MILES
profiles let prepared rows use the same reward rules during training.

Bind the names used by the export to a configured judge service. The verifier names
below are examples. All three bindings can share the same judge.

```toml
[rubrics.boxed_qa]
profile = "open-instruct/boxed-web-instruct"
temperature = 0.0
max_response_tokens = 2048

[rubrics.instruction_checks]
profile = "open-instruct/criterion-verdict"
temperature = 0.0
max_response_tokens = 2048

[rubrics.general_quality]
profile = "open-instruct/general-quality"
temperature = 0.0
max_response_tokens = 2048

[judging.bindings.boxed_qa]
judge = "general"
rubric = "boxed_qa"

[judging.bindings.criterion_if]
judge = "general"
rubric = "instruction_checks"

[judging.bindings.general_quality]
judge = "general"
rubric = "general_quality"
```

Prepared rows use the existing named-judge verifier configuration and
`metadata.judge_query`. For boxed QA, preserve the original question sent to the
pilot as `judge_query` and the reference string as the target. A missing or empty
final box earns zero without a judge call. The existing WebInstruct judge
grades the extracted answer.

For criterion grading, bind the complete list of checks as the target. Each
check needs `content` and `pass_criteria` with a value of `YES` or `NO`. Preserve
the original messages and criterion text. The judge receives the criterion and
the selected response. All checks must match their expected verdict to earn one.
The criterion judge retries an invalid or truncated verdict with SGLang regex-constrained decoding.
Use an SGLang endpoint for this binding. Exhausted retries follow the existing MILES
judge failure policy and remain
distinguishable from valid negative verdicts in the diagnostics.

Use the pilot's final-answer and truncation settings when reproducing its
difficulty measurements. Changes to rollout length or judge model warrant a new
calibration before reusing measured difficulty.
