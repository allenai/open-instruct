# Preparing dataset sources

Prepared source bundles connect datasets to MILES training without
changing their original prompts or silently narrowing their populations. The
preparation command consumes local JSONL exports from completed hygiene work;
it does not download datasets or rerun decontamination. Each input and the prior
hygiene receipt must have a SHA256. Use the latest selected dataset revision,
including Litmus v0.2 rather than both Litmus releases.

```json
{
  "schema_version": 1,
  "sources": {
    "structured-outputs-v2": {
      "adapter": "structured_v1",
      "inputs": [{"path": "clean/structured.jsonl", "sha256": "REPLACE", "revision": "PINNED_DATASET_COMMIT", "split": "train"}],
      "hygiene_receipt": {"path": "decon-receipt.json", "sha256": "REPLACE"},
      "options": {"schema_policy": "nemo_strict_v1"}
    }
  }
}
```

```bash
python -m open_instruct.miles.datasets.source_preparation plan.json \
  --tokenizer /path/to/checkpoint --output /path/to/new-bundle
```

Inputs may be raw rows or hygiene wrappers containing `id`, `raw_record` and
`provenance`. Preserve the prior hygiene decision in the input selection and
receipt; pointing at a receipt does not independently certify a new input's
cleanliness. The adapter does not select on policy reward, reserve screened
prompts, cap pool size, or rewrite messages with a new answer suffix. It records
all unsupported rows in `dispositions.jsonl`, including rows with malformed
messages, invalid schemas or regular expressions. An unknown adapter name is a
plan error and stops preparation. Long prompts remain in the pool:
set an adequate training context limit, or explicitly
name and review a shorter-context variant. Repeated prompts are counted, not
silently removed; resolve conflicting targets before qualification.

Responses API `instructions` are placed first in a single system message,
followed by the existing leading system/developer messages in their original
order, separated by blank lines. This follows
[NeMo Gym's Responses-to-chat conversion](https://github.com/NVIDIA-NeMo/Gym/blob/main/nemo_gym/models/chat_completions_converter.py)
and lets our chat templates render developer instructions through their supported
system role. Instruction text and subsequent conversation turns are preserved;
the selected tokenizer's chat template supplies the role delimiters and assistant
generation prefix. Developer messages after the leading context remain unsupported
and are recorded as omissions rather than moved across conversation turns.

| Adapter | Target and scope |
|---|---|
| `nemo_v1` | Structural dispatch for formatting, structured formats, native IF, calendars and MCQA; unknown routes are reported |
| `structured_v1` | `schema_type`/`schema_str`; explicit schema policy, all five formats and non-executing final tool calls |
| `instruction_v1` | Native instruction IDs and kwargs, including bundles in verifier metadata or args |
| `dolci_if_v1` | Published single-user Dolci IF rows or structured chat exports, with one encoded `ground_truth` bundle; optional recorded keyword correction |
| `calendar_v1` | Full final calendar feasibility from `exp_cal_state`, without a 20-event cutoff |
| `format_v1` | Existing format verifier payload; formatting only |
| `litmus_v02_v1` | Row-carried regex, answer type and matching policy; all scalar properties/methods are representable |
| `reasoning_gym_v1` | Saved entries for 104 pinned task families, including state-based graders; no regeneration or difficulty reset |
| `mcqa_v1` | Displayed options and expected answer, final-choice parser with the row's own answer regex when present; no science-only filtering |
| `math_v1` | Explicit symbolic-math source contract; proof requests are reported as requiring judged support |
| `nemo_math_with_judge_v1` | Symbolic-first math with symmetric LLM equivalence judge fallback (`nvidia/math-with-judge-v1`, see [math-with-judge.md](math-with-judge.md)) |
| `deterministic_v1` | Existing numeric, exact-text/JSON, countdown and knights contracts in `target` |
| `toolrl_v1` | Canonical ToolRL messages, tools and reference calls; original partial-credit reward (mapped onto 0 to 1 for training) and format-only answer rows |
| `single_step_tool_v1` | NeMo offline next-action routes with native conversational, function-calling or SWE-pivot comparison rules |
| `identity_v1` | Model self-identification rows (`verifier` in `{identity, identity_gated}`) with `verifier_target` mode/aliases; gated rows require non-empty `facts` (list of nonempty alias lists) or `min_non_identity_words > 0`. Optional `options.identity_config` and `options.identity_gated_config` dicts merge onto the tuned H210 defaults |

New registries use
`open_instruct.miles.rewards.deterministic_verifiers.DeterministicVerifier`.

## Offline tool-call datasets

ToolRL and NeMo's single-step tool datasets teach the next action from an existing
conversation. Their prompts include tool definitions, previous calls, observations
and reasoning. Training generates one next response and grades it against the
source target; it does not execute the tools or require a live environment.
These are separate reward contracts, even though they share native-format parsing.

### ToolRL

The source converter reuses the prior ToolRL integration's pinned 4,000-row source,
schema translation, reference-argument conversion and dialogue-group train/holdout
split. Its immutable source is
[ToolRL revision 8cee13ec0ca7](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840).
To reproduce canonical rows offline:

```bash
python -m scripts.data.rlvr.toolrl --input /path/to/rlla_rl.json \
  --output-dir /path/to/toolrl-canonical
```

The converter checks the source SHA256 and writes `train.jsonl`, `eval.jsonl`
and `source-manifest.json`, including every rejected source coordinate. These
are intermediate records. Use `toolrl_v1` in the source plan above, with the
hashed `train.jsonl` input and the existing hygiene receipt, then run
`source_preparation`. Keep `eval.jsonl` out of training. The adapter validates
reference and historical calls against their schemas and reports malformed rows
as omissions; it does not silently truncate long histories or choose rows by reward.
Native XML parameters allow unquoted strings when `string` is one of a union's
types, such as `["string", "null"]`. JSON values still use their declared types;
duplicate JSON keys and nonfinite values remain invalid.
Canonical source strings in unions retain their original type, including numeric-looking
IDs and the literal string `null`. In XML calls, quote a string as JSON when its
bare form would also match another allowed type (for example, `"5"` for a
string/integer union); Pythonic calls carry literal types explicitly.

`options.tool_format` is `olmo_pythonic_v1` by default; use `olmo_xml_v1` for
the XML template from the earlier ToolRL experiments. Preparation checks the
template and records whether its generation prefix already supplies `<think>`.
Historical reasoning is embedded in assistant content for templates that do not
consume `reasoning_content`. Literal tool/parameter names may contain spaces,
digits or parentheses: they remain unchanged and are parsed without executing
Python. Keep `core.reward_final_answer_only: false`, since ToolRL grades the
reasoning/answer boundary as well as the calls.

| Target | Published reward | Training reward (default) |
|---|---|---|
| One or more reference calls | Format credit 0 or 1, plus native multiset-name overlap and greedy argument matching from −3 to 3; total −3 to 4 | The published total mapped linearly onto 0 to 1 |
| No reference calls | Plain response format only, from 0 to 1; no factual correctness check | Unchanged |

The reward factory is `open_instruct.miles.rewards.toolrl.ToolRLVerifier`. It
returns the training reward on 0 to 1 by default. Without
`grpo_std_normalization`, a prompt group's advantages scale with its reward range;
every other MILES verifier is on 0 to 1. Structured run files default this
normalization to off; the raw MILES parser defaults it to on. With normalization
on, the affine rescaling leaves advantages unchanged apart from numerical
stabilization; the floor gate still fixes the truncation incentive on the
published scale. Diagnostics keep the published values (`partial_score`,
`binary_score`). The mapping is one positive rescaling per row, so the ordering
and relative spacing of responses within a group are those of the published
reward. Set the verifier
config `unit_scale: false` to train on the published scale. When resuming a run
started on the published scale, set this explicitly to avoid changing reward
scales mid-run. The truncated-response gate gives a response the verifier's lowest score for that row (0 by default, −3
for a call row on the published scale), so a truncated response never outranks a
completed wrong answer. Any verifier score outside 0 to 1 is logged once per
verifier as a warning.

The 2026-11-06 local first-pass check reproduced the prior 3,506 training rows
and 80 held-out rows exactly; the converter reports 414 malformed or unsupported
raw records separately. Six previously identified schema-invalid training
rows were quarantined. All remaining **3,500** rows passed prompt preparation,
reference-action rendering/reward checks and the whole-pool training loader:
3,056 call targets and 444 format-only targets. Maximum prompt length was 3,570
tokens; the nine rows previously deferred at 2,048 tokens are retained. Gold,
wrong, near-miss, empty and truncated controls passed for both reward categories.
This validates the integration, not an independent semantic relabeling or a new
learning run. The existing BFCL overlap report contains only short embedded
matches (one to four words); the receipt preserves those review flags and does
not assert independent benchmark cleanliness.

The corrected v2 release recovers one additional string-union row, reducing
conversion omissions to 413 and increasing the qualified training pool to
**3,501** rows. The original 80-row holdout and all previously retained rows are
unchanged. Full-pool qualification and 15 runtime controls passed.

### NeMo single-step tool routes

`single_step_tool_v1` selects the source's `agent_ref.name`: ordinary
`single_step_tool_use_with_argument_comparison_agent`,
`toolcall_schema_single_step_tool_use_with_argument_comparison_agent`, or
`swe_pivot_single_step_tool_use_with_argument_comparison_agent`. It uses the same
explicit `tool_format` options as ToolRL. Unknown routes require an explicit
reviewed profile, rather than guessing from the prompt.

Comparison code and profile settings are pinned to
[NeMo Gym 966145fc02ae](https://github.com/NVIDIA-NeMo/Gym/tree/966145fc02ae58b887fd49379675604cc38fdd43/resources_servers/single_step_tool_use_with_argument_comparison).
The native string word-count thresholds are 0.1 for conversational/function-calling
and 0 for SWE-pivot; numeric tolerance is 1e-6. Zero word-count tolerance still
ignores word order. Calls take precedence over accompanying prose; with native
parallel-call rewarding disabled, surplus calls are not penalized when the expected
calls match. A message target rewards any nonempty assistant prose, not semantic
equivalence to the reference message. Preserve these upstream comparison
limitations for initial mixing; investigate stricter behavior separately rather
than silently changing reward semantics. Response parsing/resource failures score
zero with diagnostics, while malformed targets remain fatal verifier errors.

Only the text after the reasoning is an action, as in NeMo Gym, which receives
reasoning as a separate output item. A response whose reasoning never closes scores
zero (category `unclosed_thinking`), and prose or calls written inside the reasoning
never count. Thinking chat templates end the prompt with `<think>`, so the response
contains only the closing tag; the reward step reads each sample's rendered prompt to
tell the verifier whether the response starts inside reasoning. Prepared labels are
unchanged. Direct callers of `SingleStepToolVerifier` must pass
`prompt_opens_reasoning=True` when their rendered prompt ends with `<think>`;
otherwise tag-less text is treated as a non-thinking reply or action. Message-list
prompts are not inspected for an opening tag. A literal `<think>` anywhere in the
selected action region, even inside a quoted string, is conservatively treated as
reopened, unfinished reasoning.

These routes do not implement SWE patch execution, Workplace Assistant state
changes, browser interaction or Lean compilation. Those environment-dependent
routes remain separate integration work.

Litmus preserves row-specific answer formats and tolerances. The versioned
`litmus_scalar_v1` contract deliberately requires complete finite numeric or
explicit boolean captures; it does not recover an incidental number from malformed
text or treat arbitrary nonzero numbers as true. A row needs an explicit
one-capture `output_regex` and a nonempty scalar `expected_answer`. The matching rules are `isclose`, rounded-integer
`exact`, absolute/relative windows, boolean equality and normalized string
equality. This expands *verifier wiring*, not independent scientific validation:
new property/method strata still need reference checks and positive/near-miss
controls before qualification. Tool-dependent chemistry remains unsupported by
single-turn training even when its final scalar can be graded.

Litmus regex matching has a 100 ms budget. As with the other local validation
adapters, a timeout always returns zero with `status: timeout`, the error and
elapsed time in diagnostics; there is no policy setting. Invalid targets and
unexpected failures still raise from the verifier. Qualification rejects timed-out controls, even
though training can continue with zero reward for a timed-out response.

Managed training uses `rollout_reward`: if an individual verifier raises or a
judge reports a failed grade, the response is ungraded rather than scored zero.
By default (`core.exclude_ungraded`) it stays in its prompt group with zero
advantage and a zeroed loss mask and leaves the group baseline; W&B reports
`rollout/verification/ungraded_samples` and `ungraded_fraction` per collection.
With that exclusion disabled, the reward is missing instead and the pinned MILES
collector discards the entire prompt group (including healthy sibling responses)
and draws replacements; `rollout/verification/omitted_records` counts these
missing-reward prompt groups per collection interval, including groups that never
enter the training batch. Both count sampling attempts, not distinct source IDs;
legitimate wrong answers and local validation timeouts do not count. The native
`rollout/dynamic_filter/drop_group_has_missing_reward` counter remains available
too. Diagnostics retain the verifier name/error on the failed sample, with bounded
failed-input captures under `<save>/verifier_failures`.

Offline qualification and evaluation remain strict; registry construction and
routing/configuration errors also remain fatal. **Open decision:** how many or
what fraction of omissions should stop a run. No tolerance setting or abort
threshold is introduced here. A sustained verifier outage can therefore keep
collection waiting for replacements; W&B receives the count when collection
logs, while individual failures are logged immediately.

Structured tool-call rows are final-answer tasks, not tool-execution environments.
The adapter preserves every function declaration and renders it through the Olmo
Pythonic tool template. The verifier requires exactly one `<function_calls>` call,
the declared function name and payload key, and a schema-valid payload. It never
executes the call. CSV/object and TOML/array root requirements are recorded as
unrepresentable: the native parsers cannot produce those shapes.
Structured preparation resolves each local schema reference in its own `$id`
scope, without fetching external resources. Missing pointers or anchors are
quarantined as invalid targets before training, even in optional branches.
Valid nested resource identifiers remain supported.

ReasoningGym uses `reasoning-gym==0.1.25`. The 33 families inheriting its substring
scorer use exact answers; custom scorers retain native partial credit. Empty and
ambiguous answers score zero. Legitimate empty AB/equation solutions can use the
explicit `""` answer. State-based tasks need their puzzle metadata, not a fabricated
reference. Literal and symbolic answers are checked against a non-executable
grammar before native parsing. Malformed factorization, grid, action-plan and
nonfinite probability answers score zero with diagnostics. Puzzle24 additionally
requires the actual puzzle numbers and an exact total of 24. A five-second response
budget and outer worker deadline return zero on timeout; qualification rejects
such controls. Invalid targets and unexpected worker errors remain fatal.

The catalog initially says `prepared`, not `qualified`. It cannot be resolved by
the named-source resolver until reviewed controls and the training loader path
have passed. Integration readiness, representative policy evidence and downstream
training benefit remain separate fields of evidence. Historical measurements
from changed populations do not qualify these bundles.

See [dataset reward verifiers](dataset-verifiers.md) for the structured-output,
instruction and calendar contracts and their runtime dependencies.

## Explicit Dolci keyword correction

Historical Dolci IF prompts say “Include keyword X” but use `keywords:word_once`,
whose historical grader requires exactly one regex match. Preserve that identifier
for compatibility. To keep those prompts unchanged while grading inclusion,
select the correction explicitly in the source plan:

```json
{
  "adapter": "dolci_if_v1",
  "options": {"keyword_inclusion": "at_least_once_v1"}
}
```

Include the usual pinned `inputs` and `hygiene_receipt` fields alongside this fragment.
This adapter consumes Dolci IF rows with one `ground_truth` entry
(the existing JSON/Python singleton wrappers are accepted). `dataset` may be absent
for Dolci-RLZero-IF-7B; if supplied, it must be `["ifeval"]`. The explicit adapter
selection identifies the IF-only source; it does not infer a route for mixed data.

Published single-user `prompt` strings such as `user: Solve this problem…` are
converted directly to `[{"role": "user", "content": "Solve this problem…"}]`.
Only the initial, exact `user: ` serialization prefix is removed; all remaining
whitespace and text are preserved. No separate conversation exporter is needed.
Use the preparation command above on local JSONL rows (or hygiene wrappers),
selecting the IF-only rows when exporting a mixed Dolci dataset to JSONL. Existing
source hashes, revision, split, and hygiene receipt requirements still apply.

Flattened strings with additional newline-delimited role labels are ambiguous:
they could represent additional turns or quoted dialogue. These receive an
`ambiguous_dolci_conversation` omission in `dispositions.jsonl`. Other leading
role serializations receive `unsupported_dolci_role_serialization`. Recover these
from an authoritative conversation representation and supply structured messages,
e.g. `input: [{"role": "user", "content": "..."}]`; do not guess turn boundaries.
Structured message content is never scanned for role labels or stripped, so real
text starting with `user:` remains intact. Ordinary strings without a role prefix
remain ordinary user content. Token-only exports still need upstream decoding.
This conversion is specific to `dolci_if_v1`; other adapters are unchanged. The
prepared bundle uses `ManifestIFVerifier` and normal fraction-of-constraints grading.

The default policy is `preserve`. With `at_least_once_v1`, each `keywords:word_once`
constraint becomes `keywords:frequency` with arguments
`{"keyword": X, "frequency": 1, "relation": "at least"}`. The final user message
must contain the audited sentence `Include keyword X in your response.`. The
keyword must contain only ASCII letters with no surrounding whitespace, matching
the audited Dolci rows: the existing frequency checker treats keywords as regexes,
so expanding this repair to arbitrary punctuation would require a separate decision.
Unrecognized wording or keyword shapes are reported as omitted rows. Other
constraints and prompt text are preserved; existing admission screens still apply.
An already-present frequency constraint remains a separate constraint in the bundle.

Each prepared row records `original_target_sha256` and `target_transformations`,
including the correction version, constraint index, old/new identifiers, and
`from_kwargs`/`to_kwargs`. The catalog records the selected options and transformed
row/constraint counts; the original input hash and saved plan remain available.
Write a new bundle rather than replacing historical artifacts. The option is
rejected for other adapters: NeMo sources retain their original keyword identifiers
and grading. Existing `run_data` and older trainer paths also keep exactly-once
grading unless they explicitly consume corrected prepared targets. There is no
runtime switch based on dataset origin and no new checker identifier.

The shared `word_once` prompt generator now explicitly says “exactly once” for
future generated examples. This does not rewrite existing dataset prompts.

## Qualification and publication

Source preparation and qualification run before training. Keep the qualified
bundle together: `catalog.json`, `qualification.json`, and each source's
`prompts.jsonl`, `verifiers.json`, hygiene receipt, and dispositions. The prompt
JSONL contains rendered input text, verifier targets, and source metadata; the
verifier registry selects trusted reward implementations and their configuration.

Qualification itself (reviewed controls, whole-pool loader validation, quarantine
review and GPU coverage) is owned by the
[RL Data Workbench](https://github.com/allenai/rl-data-workbench), which calls this
repository's adapters, loader and registered rewards from a pinned checkout.

Qualification receipts bind each source to the SHA-256 hashes of its prompt data
and reward configuration. Catalog resolution verifies both those bindings and the
files themselves. Updating a catalog's file hashes cannot reuse an old receipt:
changed artifacts must be requalified. Receipts without these bindings also need
requalification. Moving an unchanged bundle preserves qualification because the
bindings use content hashes rather than absolute paths. These checks apply to
machine-readable qualification receipts; trusted catalogs with manual qualification
annotations remain a separate, manually reviewed path.

```bash
python -m open_instruct.miles.datasets.source_catalog qualified-bundle/catalog.json \
  --source my-source=1.0 --output data.toml
```

The catalog command emits source paths and mixture weights for the training
config. It does not embed the receipt into that config. At run preparation, MILES
writes its own source JSONL files, verifier registry, `mixture.json`, and
`manifest.json` containing input/output hashes and preparation settings. Resume
checks those hashes. Retain the qualified bundle alongside the run evidence:
the run manifest establishes what data was used, while the qualification receipt
records which controls passed for those source artifacts. Direct-path training
configs do not automatically enforce catalog qualification.

Large prepared files are streamed during training preparation, serialization and
resume hashing. Code-test payloads remain complete without requiring several
whole-file copies in memory. Identity and prompt-hash indexes still scale with the
number of rows.

## Complete-test code sources

`acecode_v1` uses the original `context_messages` when present and preserves every
`test_cases` assertion. `livecodebench_v1` reads
`verifier_metadata.unit_tests` (`inputs`, `outputs`, optional `fn_name`). It retains
all aligned pairs and distinguishes stdio from module/Solution function calls.
The maintained execution client is shipped in
`open_instruct.code_utils.execution_client`; no private service package is needed.
It was ported from client revision `103ca279b35e8e81d118947f82b72c22676c6540`.
The executor implementation is not part of this client.

Each source plan must supply trusted service configuration, outside raw rows:

```json
"code_service": {
  "api_url": "https://1n7avfskve.execute-api.us-west-2.amazonaws.com",
  "expected_source_sha256": "f8ee353acb3e49580439ae1dbdb1cbb66550e9f4fbc5f2dcb64feb5c64cc5905",
  "max_execution_time": 1.0,
  "total_timeout": 600.0
}
```

Configure only the Beaker secret **name** in the launch configuration:

```toml
[launch.secrets]
CODE_EXECUTION_TOKEN = "your-code-execution-beaker-secret"
```

Beaker injects `CODE_EXECUTION_TOKEN` at runtime. Its value never belongs in
plans, rows, qualification reports, `launch.env` or the image. Reward is one
only when **every** test passes. All tests execute, including after a failure;
suites above 2,000 tests are partitioned without truncation. Each partition uses
the configured total client deadline, and each test uses a fresh interpreter.
Syntax/runtime errors and execution timeouts are zero; infrastructure, incomplete
result and service-source mismatches raise. A returned partition must explicitly
report `ok` or `completed`; any other or missing status becomes a top-level
service failure. Training excludes the ungraded response (or omits its group
when exclusion is disabled), while offline scoring and qualification fail. Reports retain partition diagnostics and request identifiers,
and complete-code records participate in `rollout/code_verifier/*` metrics.

The service owner's 2026-11-06 scaling panel supersedes the original eight-request
guidance. Reserved Lambda concurrency is now 900, with no provisioned warm
baseline. The panel tested 12, 16, 32, 64 and 128 concurrent HTTP requests:
38,056 requests and 542,262 test outcomes completed with no retries,
infrastructure failures, throttles or scoring differences from the sequential
baseline. Timeout recovery passed, and CloudWatch confirmed scaling with zero
throttles. At 128 concurrent requests, the selected workload sustained 266.6
requests/second (about 60 complete solutions/second).

The configured ceiling of 900 is not a tested operating point: load qualification
reached 128 concurrent HTTP requests, with roughly one minute of submissions per
phase followed by draining. Capacity is shared across runs; keep pending work
bounded and account for overload. End-to-end multi-run admission/backpressure
remains to be validated. Service version 9 and the client/source pins above are
unchanged. Evidence: `docs/scaling-load-validation-20261106.md` and its companion
JSON in the `allenai/code-execution-service` repository (service-owner report).

The Nemotron-backed `livecodebench_v1` adapter automatically selects the pinned
`nemo_v1` output comparison through `prepare_nemotron_tests`; there is no training
comparison option. Whole-line yes/no verdicts ignore case, floating stdio tokens
use NeMo's 1e-6 tolerance while integer tokens stay exact, and function results
use the native scalar/list comparison rules. AceCode retains its original assertions.
The client rejects a service that does not advertise the required comparison;
unknown outcomes never become zero rewards. Existing prepared Nemotron bundles
must be rebuilt and qualified so they contain the new comparison metadata and
function assertions. Update their trusted service source pin as well.
See the pinned [NeMo comparison contract](https://github.com/allenai/code-execution-service/blob/4cab7e85e8748db501163e6cbbc5ab7c041692af/docs/nemotron-comparison-contract.md)
for exact rules and the 10,053-case native-checker differential validation.
This closes the comparison implementation gap; whole-source dataset qualification
and end-to-end training-load validation remain separate gates; the bounded
service-load panel above is complete.

### Alternative valid code outputs

Some questions permit arbitrary output order, any tied optimum or any valid
construction, while their supplied tests accept only one reference output. For
example, an AceCode TwoSum question allows either index order but its assertion
accepts `[0, 1]` and rejects `[1, 0]`; a Nemotron string-construction task similarly
rejects a different valid string. These are limitations of the supplied grading
contracts: [NeMo compares reference outputs](https://github.com/NVIDIA-NeMo/Gym/blob/bd6f5f0d8f3a56cbf3f7e1d2d4a1d2220b7ff6fe/resources_servers/code_gen/lcb_integration/testing_util.py),
and [AceCode executes the supplied assertions](https://github.com/TIGER-AI-Lab/AceCoder/blob/e37ef2aea2e3710be6b06e9a91dd92c98321df96/src/acecoder/evalplus_eval.py#L160-L168).

**Deferred investigation:** consider recovering original special judges or adding
task-specific property checkers, with valid-alternative and invalid-output
controls. Unordered comparison must preserve multiplicity where required;
construction and optimality tasks need their own checks. This would intentionally
diverge from upstream grading and requires a separate review of reward changes.
For now, preserve the upstream tests and comparisons; this concern does not
introduce new filtering, repairs or a qualification blocker. Such false negatives
are ordinary zero rewards, not missing grades, so they do not count as ungraded
responses or omitted records.

## Native language constraints

Preserve the native checkers' behavior when language detection raises
`LangDetectException`: the language constraint passes. Both our existing IFEvalG
checker and [NeMo's pinned upstream checker](https://github.com/abukharin-nv/verifiable-instructions/blob/f46a5ac87b1400a4f8973039844b6be9b56e3faf/verifiable_instructions/instructions.py#L137-L186)
use this fallback. An unclassifiable answer is not necessarily a language
violation: `42` can correctly answer an English question without containing
detectable language. This is an intentional acceptance of ambiguity; do not
replace it with a zero reward or omit the source row solely for that reason.

The uppercase/lowercase English checkers retain their separate case tests;
digits alone fail those tests before language detection runs. A successfully
detected language that differs from the required language still fails.
The NeMo adapter admits all three language-related checkers using their existing
native semantics, without a separate classifier-calibration gate.

The upstream detector is randomized: identical responses can receive different
language labels and therefore different rewards. Short or ambiguous text is
particularly susceptible, but length alone does not guarantee stability (for
example, a long multilingual response can remain ambiguous). See the
[detector's documentation](https://github.com/Mimino666/langdetect#basic-usage).
Preserve upstream behavior without introducing a fixed seed or replacing the
classifier in this integration. TODO: evaluate a better language classifier on
representative training responses, including short answers, mixed languages and
case constraints; measure accuracy, repeatability and reward changes before
adopting it. This follow-up is outside the current integration's scope and is
not a qualification blocker. Admission does not establish classifier accuracy.

## Reference judges and routed blends

`reference_judge_v1` preserves a nonempty reference from `expected_answer` (or
explicit `options.reference_field`) and the full conversation in `judge_query`.
It uses the named judge marker `reference_judge`. Configure that
name in the run's `[judging.bindings]` using the same approved service and rubric
for training. Qualification requires a resolved registry and live
positive/negative controls. This draft has not launched or calibrated a new
judge service. A generic reference judge is a new explicit reward contract, not
an assertion of parity with a dataset's original judge prompt/model or a hybrid
math-plus-judge scorer.

For blends, `routed_v1` selects adapters through an explicit field and mapping:

```json
{"adapter":"routed_v1","options":{"field":"agent_ref.name","routes":{"math_with_judge_simple_agent":{"adapter":"reference_judge_v1"},"instruction_following_simple_agent":{"adapter":"instruction_v1"}}}}
```

Unknown routes are reported as omissions; no fallback turns them into math or
incorrect answers. Routes cannot recursively dispatch. Select `math_v1` only
when intentionally declaring a symbolic-answer contract; use
`options.reference_field="final_answer"` for DeepMath. The source's native
messages remain intact. The runtime registry and prepared target encode the
selected reward semantics.

## Coverage and remaining work

Released source variants, their counts, qualification scope and artifact
locations are recorded in the RL Data Workbench. Source support does not imply
that every route in a heterogeneous upstream blend has its required judge or
execution environment.

Keep these follow-ups separate from the released maintained-verifier pools:

| Area | Remaining work |
|---|---|
| Judged/hybrid math, proof, GenRM, rubrics, safety and abstention | Preserve each upstream judge prompt, parsing and aggregation contract; deploy and calibrate the matching service. A generic reference judge is not parity. |
| Workplace, SWE execution, Lean, browser and other interactive tasks | Actual environment integration and recovery checks; offline next-action tool grading does not implement these environments. |
| Alternative valid code constructions, arithmetic grammar and language detection | Preserve the documented upstream behavior for the first pass; investigate deliberate changes separately. |
| Runtime verifier outages | Omitted-group W&B metric is implemented; the systemic-failure stopping threshold remains an explicit open decision. |
| Semantic data quality | Qualification covers loader/reward integration and reviewed controls, not every source reference's scientific or mathematical correctness. Investigate observed training failures without retroactively selecting rows by policy success. |

## Tool formats and pre-rendered template provenance

Offline rendering remains supported. Render with the selected starting checkpoint's
own tokenizer and chat template; do not replace its template to satisfy a dataset
format label. Olmo 3.5 tool plans use `tool_format = "olmo_xml_v1"`. Structured
function answers additionally select `tool_call_format = "olmo_xml_v1"`; the
legacy `olmo3_pythonic_v1` answer contract remains available for older checkpoints.
Changing these options requires rebuilding targets and rendered inputs, not only
editing a label in an existing artifact.

Source preparation records the SHA256 of the effective template string in
`metadata.rendering_template_sha256`. The prepared-data loader checks a supplied
hash against the starting checkpoint's effective template before accepting the
row. Legacy prepared inputs without this field remain readable and warn once per
source on fresh preparation and resume; they do not gain a claim of verified
rendering provenance. Task-mode and adopted-manifest inputs rendered during the
run do not emit that legacy warning. Resume parses each prepared row once:
training rows get IF-target and template checks, evaluation rows get template
checks only, without retokenizing or rewriting either partition. Source
preparation uses the shared checkpoint tokenizer loader, preserving the serialized tokenization backend.

### Re-rendering prepared prompts for a new start checkpoint

When the start checkpoint changes, its chat template can differ from the one the
prepared prompts were rendered with, even when the rendered text would not change.
Data preparation then stops with "Prepared rendering template hash differs from the
checkpoint chat template; re-render inputs". Re-render the prompts with the new
checkpoint's tokenizer before launching:

```bash
python -m scripts.miles.rerender_prompts INPUT.jsonl.gz NEW_CHECKPOINT OUTPUT.jsonl.gz
```

The tool renders `metadata.messages` with the checkpoint's chat template and
recomputes the template hash and saved prompt token fields. MILES rebuilds its
run-specific token cache for the new export. Tool rows also use
their saved function declarations and must be compatible with the new template's
tool-call protocol. ToolRL's `think_prefix_in_prompt` is recomputed in the label
and verifier target. An older structured tool export without saved declarations
needs to be exported again before it can be re-rendered.

The command writes a new file atomically using a hard link. It stops on an
unsupported row or if the output or report already exists. The report records
file hashes, template hashes, and how many prompts changed. Point
`data.prompt_data` at the output in a new run root. Qualification receipts bound
to the old file hash do not carry over. For a new Workbench release with
updated qualification evidence, render and export from the canonical collection.

Prepared files and checkpoints are usually on WEKA, so run the tool as a small CPU
Beaker job. Use an image built from open-instruct at or after this tool was added
(the launcher's MILES image works: the repository is at `/opt/core-rl`). Mount every
bucket the checkpoint's files link into (SFT exports on `olmo-3p5-post-checkpoints`
can be symlinks into `olmo-3p5-checkpoints`):

```yaml
version: v2
budget: ai2/oe-other
tasks:
  - name: rerender-prompts
    image: {beaker: IMMUTABLE_IMAGE_ID}
    command: [bash, -c]
    arguments:
      - >-
        cd /opt/core-rl && python -m scripts.miles.rerender_prompts
        /weka/olmo-3p5-post-checkpoints/robertb/miles/h196-dolci-control-20261113/inputs/dolci.jsonl.gz
        /weka/olmo-3p5-post-checkpoints/PATH/TO/NEW_CHECKPOINT
        /weka/olmo-3p5-post-checkpoints/YOUR_USERNAME/miles/inputs/dolci-NEW.jsonl.gz
    datasets:
      - {mountPath: /weka/olmo-3p5-post-checkpoints, source: {weka: olmo-3p5-post-checkpoints}}
      - {mountPath: /weka/olmo-3p5-checkpoints, source: {weka: olmo-3p5-checkpoints}}
    resources: {gpuCount: 0, cpuCount: 8, memory: 64GiB}
    context: {priority: high, preemptible: true}
    constraints: {cluster: [ai2/holmes, ai2/jupiter]}
    timeout: 2h
    result: {path: /output}
```

Submit it with `beaker experiment create rerender.yaml --workspace ai2/olmo-instruct`.
Re-rendering the 84,577 H196 Dolci rows for the H258 SFT export took one such job
(Beaker 01M7WAR5PQHAE30C4DXWYP10XH, with the prototype of this script): every input was
byte-identical and only the template hash changed.

New XML next-action references must satisfy their declared argument schemas and
retain full comparator reward after serialization and parsing. Incompatible
references are reported through the existing omitted-row dispositions. This
includes contradictory reference types and values that the native XML grammar
cannot represent unambiguously. No tool is executed during this check. Structured
XML answers retain the selected function, payload key and JSON-schema reward;
malformed, duplicate and wrong-function calls still fail.

XML function answers also resolve property schemas behind root `$ref` and
composition keywords, retaining nested resource scopes. Decoding applies all
matching `patternProperties` schemas and uses typed `additionalProperties` only
when neither an explicit property nor a pattern matches. Instance numeric overflow
or recursion limits during decoding use the same zero-reward diagnostics as final
schema validation; invalid target configurations remain fatal.

XML parameter schemas guide decoding, including references and composition. A
parseable value that has the declared JSON type but violates a constraint such as
`minimum`, `enum` or a nested `required` field remains available to the task's
comparator, preserving ToolRL partial credit. Empty-schema parameters keep the
native string spelling. Structured-output grading still validates the entire
final instance against its full schema; invalid source references still fail
preparation admission independently of response parsing.

## Abstention-aware factoid QA

Use `nemo_abstention_v1` for Nemotron-RL-QA-Abstention-v1. It preserves system/user inputs and factual references and requires the named `nvidia/qa-abstention-v1` rubric. See [abstention QA](abstention.md) for reward semantics, service configuration and qualification limits.
