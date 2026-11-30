# Models and checkpoints

The MILES path uses an HF descriptor/tokenizer for SGLang and constructs the
training model through the Core adapter. Live weight publication exports tensors
in serving layout; it does not write and reload an HF directory every update.
There is no Megatron checkpoint conversion in this path.

| Model family | Route |
|---|---|
| Conventional Olmo MoE | MoE adapter; choose a compatible HF descriptor |
| KDA/latent MoE | MoE adapter, including async training and routing replay |
| Hybrid MoE with Q/K gains and scalable softmax | MoE adapter with automatic fused-rounding serving; see [hybrid MoE support](moe-model-support.md) for limits |
| Dense Olmo 3 | Separate FSDP adapter with resume, HF export and serving reload; full-model learning with nonzero gradients is untested |
| Other HF architectures | Do not infer support from safetensors or tokenizer compatibility; inspect the model factory and check model and workload support before choosing a backend |

For dense-model training, the existing [Core/vLLM and DeepSpeed/vLLM GRPO
workflows](../algorithms/grpo.md) remain current alternatives. MILES is the
recommended path for supported Olmo MoE models; its dense Olmo 3 adapter is less
extensively validated.

For the authoritative factories inspect `miles/backends/core_utils/models.py`,
`moe_models.py`, and `standard_models.py`. Both `grpo.py` and the MILES path
use OLMo-core, but have different orchestration and serving implementations.

## Inputs

`model.format="hf"` requires config.json, safetensors weights and a usable
compatible tokenizer/chat template. `model.format="olmo_core"` also requires
`model.hf_template` for export. `conversion.hf_output` is the prepared HF directory;
Core conversion currently disables forward validation, so conversion success is
not a numerical or routing-parity certificate.

Preserve router storage/computation precision and architecture metadata. The
KDA/latent models expect BF16 stored routers with FP32 router computation; check
both in a new export. Do not blindly cast a checkpoint to address a mismatch.

Preparation treats sources as read-only. HF staging references source weights:
retain the source for the run's lifetime. Paths, descriptor, task rendering and
chat template determine the effective model input; matching a weight filename
alone is insufficient for a comparison.

Checkpoints trained with Elastic MoE (EMo) carry non-null `emo_*` fields in
`config.json`, which the OLMo-core RL builder rejects by default. Set
`model.ignore_emo = true` to clear those metadata fields in the staged
`prepared/hf/config.json` copy (leaving the source checkpoint untouched) and
run standard full-expert RL. When any EMo pool field is set, `model.ignore_emo = true`
fails closed unless `emo_eval_document_expert_pool` is explicitly set and equals
`n_routed_experts`. Because `model.ignore_emo` is part of the recorded run and
model identity, resume existing runs with their original run spec rather than
toggling it in place.

## Save, resume and export

Core writes native distributed checkpoints synchronously. `training.save_interval`
counts collections; use one optimizer update per collection if comparing that
cadence directly with update numbers. `output.export_hf=true` requests a final HF
export, separate from the recoverable native optimizer checkpoint. Megatron
`async_save` and retention settings are not substitutes.

Native checkpoints roll by default: after each commit, only the newest
`core.checkpoint_keep_last` committed checkpoints (default 1) and every
`core.checkpoint_keep_every`-th completed update (unset by default) remain; the
others and their MILES cursors are deleted, interrupted saves are left alone, and
the final save is always the newest. Set `core.checkpoint_keep_last` to a larger
count, or explicitly unset it, to retain more. Retention never touches a
checkpoint loaded from another run's root.

`launch.auto_resume=true` permits supported Beaker retries. Workflow preparation
is reused only for the same recorded specification; the latest completed native
checkpoint is loaded when present, otherwise training restarts from the input.
Multi-node configurations may keep auto_resume=true; a restart into the same
output root adopts the newest completed checkpoint and continues the rollout
cursor. Forced preemption, and restarts of runs carrying a managed judge, are
untested. Manual relaunch with the same unchanged specification/output root can adopt a completed
checkpoint after failure; a completed run root cannot be overwritten. Do not
change the recipe in-place and call it a resume.

Rollout cursor checkpoints preserve pending prompts for regeneration under the
restored policy. In synchronous runs this includes groups retained in the partial
rollout buffer; in fully asynchronous runs it also includes in-flight and queued
unconsumed groups. Resume discards partial responses and regenerates these groups
from their original prompts. Saving does not reset the live buffer, so an
uninterrupted synchronous run can continue its partial responses normally.
Older synchronous cursor checkpoints lack this ledger: they still load, with a
warning that any buffered prompts omitted from the checkpoint cannot be recovered.

Budget checkpoint disk space, synchronous save time and startup load time. See
[operations](operations.md) for artifact/completion checks.

## Using a template that does not ship with the checkpoint

Point `model.hf_template` at a tokenizer directory, for example a local snapshot of
`allenai/dolma2-tokenizer-olmo35`, and preparation stages that directory's tokenizer,
chat template and stop-token `generation_config.json` over the checkpoint's own. The
vocabulary must match the checkpoint's; the Olmo 3.5 tokenizer is vocabulary-identical
to the base dolma2 tokenizer, so only the template changes. Both the trainer's scoring
and the serving engines read the staged directory, so prompts, stop tokens and
log-probabilities all follow the override. Runs prepared under different templates are
different conditions: compare them through a fresh evaluation with an explicit
rendering and scoring protocol.

For new runs, use [background olmo-eval](background-evaluation.md) to evaluate
HF snapshots and retain responses and scores. Keep the tokenizer, generation
settings and scoring protocol consistent across checkpoints being compared.

```toml
[model]
source = "/weka/oe-training-default/YOUR_USERNAME/checkpoints/policy-hf"
format = "hf"
hf_template = "/weka/oe-training-default/YOUR_USERNAME/tokenizers/compatible-template"
```
