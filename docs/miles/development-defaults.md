# Development defaults

This page is light guidance from developing the MILES GRPO path. Each entry gives
a starting point and what to weigh when changing it. Unless an entry says
otherwise, a default is **not established as optimal, or even good**, for any
particular model, scale or task; it is simply where to begin. Where the
maintained example TOMLs encode a choice, the example is authoritative.
The demo configs are the baseline for configuration options unless otherwise
stated; document deviations in each experiment, including objective changes.

## Objective and data

The maintained examples enable final-answer grading with
`core.reward_final_answer_only=true` and `reward_reasoning_mode="required"`.
Use `"none"` explicitly for a non-thinking policy/template. The library default
remains false for compatibility with existing runs; see [grading contracts](grading.md).

- **Tiny learning batch and LR** (`node` and `three-node`): 256 prompts × 8 responses,
  batch 2,048 and constant learning rate 6e-6 with no warmup. The Tiny LR/batch
  exploration used response-mean loss; retaining the separately selected token-mean
  example objective is an engineering choice, not a measured combined optimum.
- **Policy lag** (12 in both `node` and `three-node`): a higher limit discards fewer slow groups but trains on older samples; reconsider it when learning rate, group size or response length changes.
- **Loss weighting** (token mean, `miles.calculate_per_token_loss = true`): keep the demo objective in throughput trials; response-mean loss is an explicit learning-policy override. Omitted library settings retain response-mean weighting for compatibility.
- **Off-policy correction** ([REINFORCE-K](core.md#reinforce-k) with `OI_MILES_REINFORCE_K_BETA="1e-3"`, `use_rollout_logprobs = false`, `use_tis = false` in all maintained async Olmo 3.5 examples): keeps unclipped importance sampling with a reverse-KL pullback toward rollout probabilities; omitting the custom loss falls back to the library default of TIS (`use_tis = true`). Turning off-policy correction off entirely assumes inference and training probabilities agree closely.
- **Group filtering** (`training.filter_zero_std_groups = true`): groups where every response gets the same reward carry no policy gradient, so dropping them saves training work at the cost of extra generation; disable it for tiny checks that cannot produce mixed rewards.
- **Router auxiliary losses** (coefficients zero in the examples): the balancing and z-losses keep expert load even during pretraining; whether RL needs them is open, so watch the `train/moe/` load metrics if you leave them off.
- **Ungraded responses** (`core.exclude_ungraded = true`): a response whose verifier or judge failed for infrastructure reasons has no grade; it is left out of its group's baseline with zero advantage and a zeroed loss mask instead of being scored zero or taking its graded siblings down with it. See [the GRPO guide](grpo.md#ungraded-responses).
- **Truncated responses** (zero reward, `core.reward_zero_truncated = true`): responses that hit the length cap receive zero reward; this does not itself remove them from the training batch. Scoring them normally requires an explicit experiment override.

## Publication and capacity

- **Publication mode** (`refresh` for full-model async runs, `barrier` for small synchronous checks): refresh keeps generating across weight updates, so long responses span several policy versions; barrier is simpler to reason about but stalls generation at each update.
- **Engine admission** (generic default 64; the named `olmo35-b300-12.5@0.8` preset uses 512): size it from GPU memory, with `sglang_max_total_tokens = admission × context`; higher values add throughput only while memory and the router keep up. See the [example settings and limits](../../configs/miles/examples/README.md#capacity-and-qualification-settings) before transferring 512 to another model or GPU.
- **HTTP admission** (generic async default twice running admission; the named `olmo35-b300-12.5@0.8` preset uses 512/512): permits cover transit and response processing as well as generation. Additional permits can refill GPU slots or just add queueing; measure occupancy and residence time before increasing them.
- **Producer budget** (automatic when `async_max_concurrent_samples` is unset): the automatic value scales with the engine fleet; a larger budget fills engines more reliably but leaves more work to age out. The node example explicitly limits unfinished samples to 1,024. The three-node example explicitly limits unfinished samples to 3,840. These budgets are starting points for useful consumption, not targets for filling every reserved engine slot. The full three-node recipe can remain limited by collection and judging; validate sustained throughput and policy age before scaling the budget.
- **Completed buffer** (one collection by default and in `node`; four collections in `three-node`): separate from unfinished-request headroom; enlarging it retains more completed work without fixing response transport.
- **Submission granularity** (`"sample"`): engines refill as individual responses finish rather than waiting for whole groups.
- **Activation recomputation** (on for long contexts): trades extra compute for memory; turning it off is reasonable for short contexts once memory fit is checked.
- **Radix caching** (set by named presets: on for B300, off for H100; off for generic/colocated setups): the realistic-prompt comparison favored cached 512 on B300 and uncached 512 on H100. Presets are applied whole; use `inference.profile="generic"` and explicit settings to change cache mode. Cached hybrid serving needs the pinned FP32 tracked-state implementation; rebuild images after changing runtime pins. Recheck this choice for different prompt reuse and lengths.
- **Compiler cache** (on): shortens repeat startup and does not change training.
- **Weight equality audit** (off in learning templates, on in mechanics templates): startup snapshot/reset qualification is separate from the required publication protocol.
- **Trainer scoring** (`scoring_pass_required = false`): reuse the training forward only when the recipe permits it. Learning templates set `scoring_check_interval = 0` to retain startup/resume validation without periodic extra scoring forwards; off-policy correction (REINFORCE-K in the maintained async starters, or TIS when selected) and required scoring remain active.
- **Native checkpoints** (every10 updates in the learning starters): aim for roughly 1–2 hours between ephemeral recovery saves, using measured wall-clock update and save times. Retain the latest two saves, permanent 50-/100-update milestones as specified by the template, and the final checkpoint. Include startup/compilation and evaluation overhead when checking that the first complete save fits comfortably inside protected runtime. Verify actual saving, bounded retention and restored optimizer/cursor identity; automatic restart alone is not recovery. See [the template checkpoint policy](../../configs/miles/examples/README.md#recovery-checkpoints-and-preserved-milestones).

## Opt-in features

- **Expert-aware packing** (off): may reduce MoE load imbalance, but planning cost can cancel the savings; measure end-to-end update time before adopting it.
- **FP32 output head** (off): reduces probability mismatch between training and serving at some memory cost; its effect on learning is unknown.
- **Engine drain** (off): an experimental alternative to refresh that finishes requests before swapping weights; no example uses it.

## Measuring

- **Timing:** early updates include compilation and warmup, so exclude them and run long enough for update times to settle before comparing throughput.
- **Wasted work:** report dropped response tokens as well as dropped samples, since a few discarded long responses can cost more than many short ones.
- **Learning comparisons:** compare at matched wall time or generated-token budget, and evaluate on the full held-out set; small subsets are noisy enough to reverse a comparison.
- **Run length:** Beaker protects at most eight hours of minimum runtime, so longer runs should save checkpoints and enable auto-resume.
