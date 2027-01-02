# Grouped Relative Policy Optimization (GRPO)

GRPO is an online RL method used in [DeepSeek R1 paper](https://arxiv.org/abs/2501.12948) and its first appearance is in [DeepSeekMath](https://arxiv.org/abs/2402.03300)



## Implemented Variants

For supported Olmo MoE models, use the [MILES + OLMo-core integration](../miles/grpo.md).
The Core/vLLM and DeepSpeed/vLLM workflows below remain current alternatives for
dense-model training, existing workflows and historical reproduction.

- `grpo.py` is the recommended implementation for supported dense models, built on OLMo-core's native training infrastructure (FSDP). It uses Ray for distributed training with vLLM inference.
- `grpo_fast.py` is a faster variant using [packing techniques](https://huggingface.co/blog/sirluk/llm-sequence-packing) with DeepSpeed.


## `grpo.py` (OLMo-core)

### Debug Scripts

| Script | Scale | Launch |
|--------|-------|--------|
| `scripts/train/debug/single_gpu_grpo.sh` | 1 GPU, Beaker | `./scripts/train/build_image_and_launch.sh scripts/train/debug/single_gpu_grpo.sh` |
| `scripts/train/debug/multi_node_grpo.sh` | 2 nodes (16 GPUs), Beaker | `./scripts/train/build_image_and_launch.sh scripts/train/debug/multi_node_grpo.sh` |
| `scripts/train/debug/tools/olmo_3_parser_multigpu.sh` | 2 nodes, tools, Beaker | `./scripts/train/build_image_and_launch.sh scripts/train/debug/tools/olmo_3_parser_multigpu.sh` |

### Olmo 3 Scripts

| Script | Scale | Description | Launch |
|--------|-------|-------------|--------|
| `scripts/train/olmo3/7b_instruct_rl.sh` | 8 nodes (64 GPUs) | Olmo 3 7B Instruct GRPO with multi-task reasoning datasets | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_instruct_rl.sh` |
| `scripts/train/olmo3/7b_think_rl.sh` | 4 nodes (32 GPUs) | Olmo 3 7B Think GRPO with pipeline RL | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_think_rl.sh` |
| `scripts/train/olmo3/32b_instruct_rl.sh` | 12 nodes (96 GPUs) | Olmo 3 32B Instruct GRPO | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/32b_instruct_rl.sh` |
| `scripts/train/olmo3/32b_think_rl.sh` | 28 nodes (224 GPUs) | Olmo 3 32B Think GRPO | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/32b_think_rl.sh` |
| `scripts/train/olmo3/7b_rlzero_math.sh` | 9 nodes (72 GPUs) | Olmo 3 7B RL-Zero for math | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_rlzero_math.sh` |
| `scripts/train/olmo3/7b_rlzero_code.sh` | 5 nodes (40 GPUs) | Olmo 3 7B RL-Zero for code | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_rlzero_code.sh` |
| `scripts/train/olmo3/7b_rlzero_general.sh` | 5 nodes (40 GPUs) | Olmo 3 7B RL-Zero for general tasks | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_rlzero_general.sh` |
| `scripts/train/olmo3/7b_rlzero_instruction_following.sh` | 5 nodes (40 GPUs) | Olmo 3 7B RL-Zero for instruction following | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_rlzero_instruction_following.sh` |
| `scripts/train/olmo3/7b_rlzero_mix.sh` | 4 nodes (32 GPUs) | Olmo 3 7B RL-Zero mixed (code, IF, general) | `./scripts/train/build_image_and_launch.sh scripts/train/olmo3/7b_rlzero_mix.sh` |

### Key Flags

Both trainers share these flags. The table shows CLI defaults. Both entry points override
the training config's `per_device_train_batch_size` default of `8` with `1`.

| Group | Flag | Description | Default |
|-------|------|-------------|---------|
| **Training** | `--learning_rate` | Initial learning rate | `2e-5` |
| | `--lr_scheduler_type` | LR scheduler: `linear`, `cosine`, etc. | `linear` |
| | `--per_device_train_batch_size` | Forward batch size per device | `1` |
| | `--total_episodes` | Total number of episodes in dataset | `100000` |
| | `--num_epochs` | Number of epochs to train | `1` |
| | `--num_mini_batches` | Mini-batches to split a batch into | `1` |
| | `--seed` | Random seed | `42` |
| **GRPO Algorithm** | `--beta` | KL coefficient for RLHF objective | `0.05` |
| | `--clip_lower` | Lower clip range | `0.2` |
| | `--clip_higher` | Higher clip range (see DAPO) | `0.272` |
| | `--loss_fn` | Policy loss (`dapo`, `cispo`, or `fipo`) | `dapo` |
| | `--load_ref_policy` | Load and use reference policy for KL | `True` |
| **Rollout / Sampling** | `--num_unique_prompts_rollout` | Unique prompts per rollout | `16` |
| | `--num_samples_per_prompt_rollout` | Samples per prompt in rollout | `4` |
| | `--temperature` | Sampling temperature | `1.0` |
| | `--max_prompt_token_length` | Max tokens for prompts | `256` |
| | `--response_length` | Token length for responses | `256` |
| | `--pack_length` | Total pack length for packing | `512` |
| | `--async_steps` | Number of async generation steps | `8` |
| | `--active_sampling` | Enable active sampling | `False` |
| **Reward** | `--apply_verifiable_reward` | Apply verifiable reward | `True` |
| | `--verification_reward` | Verification reward value | `10.0` |
| | `--apply_r1_style_format_reward` | Apply R1-style format reward | `False` |
| **Infrastructure** | `--deepspeed_stage` | DeepSpeed stage (0, 2, or 3) | `0` |
| | `--sequence_parallel_size` | Sequence parallel size across GPUs | `1` |
| | `--num_learners_per_node` | GPUs per node for training | `[1]` |
| | `--single_gpu_mode` | Collocate vLLM and actor on same node | `False` |
| **vLLM** | `--vllm_num_engines` | Number of vLLM engines | `1` |
| | `--vllm_tensor_parallel_size` | Tensor parallelism size | `1` |
| | `--vllm_gpu_memory_utilization` | GPU memory utilization ratio | `0.9` |
| **Model** | `--model_name_or_path` | Model checkpoint for weight initialization | — |
| | `--gradient_checkpointing` | Use gradient checkpointing | `False` |
| | `--chat_template_name` | Chat template to use | `None` |
| **Saving** | `--output_dir` | Output directory for checkpoints | `output/` |
| | `--save_freq` | DeepSpeed save interval in steps. OLMo-core uses `--checkpoint_state_freq`. | `200` |
| | `--with_tracking` | Track experiment with Weights and Biases | `False` |

For details on how GRPO's HSDP sharding works, see [OLMo-core Sharding and Parallelism](olmo_core_sharding.md).

### FIPO (`--loss_fn fipo`)

[Future-KL Influenced Policy Optimization (arXiv:2603.19835)](https://arxiv.org/abs/2603.19835)
weights each token's policy loss by how much the policy changes from that token onward.
Both trainers require **`sequence_parallel_size == 1`** for FIPO so each learner sees the whole trajectory.
To try a 32-token half-life with the single-GPU debug script, run

```bash
bash scripts/train/debug/grpo_fast.sh \
    --loss_fn fipo --sequence_parallel_size 1 --num_mini_batches 2 \
    --fipo_gamma 0.978572 --fipo_kl_mode k1 --fipo_alpha 1.0
```

With one minibatch, one epoch and the default local old policy, the first forward pass
also supplies the old log probabilities. The ratio is then one everywhere. Multiple minibatches
let later updates see a policy shift.

Let $z_t = \log\pi_\theta(a_t\mid s_t)-\log\pi_{\rm old}(a_t\mid s_t)$ and
$x_t = \operatorname{clip}(z_t,-20,20)$. The trainers compute the policy ratio as
$r_t = \exp(\min(z_t,\lfloor\tfrac12\log R\rfloor))$, where $R$ is the largest finite value
of the ratio dtype (fp16 inputs use fp32). This ceiling keeps the squared ratio finite and avoids
overflow in the backward pass even when PPO clips the loss.
Equations (4)–(7) use the signed log shift, implemented as $d_t=x_t$ (`k1`) with a numerical clamp.
This implementation also supports $x_t^2/2$ (`k2`), $e^{-x_t}-1+x_t$ (`k3`), and a scale $\alpha$.
For dual-clip threshold $c$, $m_t=1$ for response tokens with $r_t\le c$ and zero otherwise.
The backward scan includes the current token and starts from $F_{T+1}=0$ in each contiguous document of length $T$.

$$
F_t = m_t d_t + \gamma F_{t+1},\qquad
w_t = \operatorname{clip}\left(
\exp\left(\operatorname{clip}\left(\alpha F_t,-M,\min(M,\tfrac12\log D)\right)\right),l,h\right).
$$

Masked tool tokens contribute zero but still advance the discount. Only response tokens receive a loss.
$M$ limits the scaled shift. $D$ is the smaller of the maximum finite values of the computation and
output dtypes. Each enabled influence bound $l,h$ is capped at $D$ before clipping.
For advantage $A_t<0$ and $r_t$ strictly above the safety threshold, clamp $w_t$ again to $[w_{\min},1]$.
The default lower bound makes this reset the weight to one as in the paper.
With $\bar r_t=\operatorname{clip}(r_t,1-\epsilon_{\rm low},1+\epsilon_{\rm high})$ using
`--clip_lower` and `--clip_higher`, the trainer applies the dual cap before weighting the policy loss.

$$
L_t=\max(-A_t r_t,-A_t\bar r_t),\qquad
\ell_t=\rho_t\,\operatorname{stopgrad}(w_t)
\begin{cases}
\min(L_t,-cA_t) & A_t<0,\\
L_t & A_t\ge 0.
\end{cases}
$$

The train/inference correction $\rho_t$ multiplies only the policy loss. The separate reference-policy
KL penalty is added afterward. The dual cap, asymmetric PPO bounds and configurable safety floor are
trainer choices. The paper's Eq. (8) gives the underlying clipped policy objective.

| Flag | Default | Tuning guidance |
|------|---------|-----------------|
| `--fipo_gamma` | `0.95` | Set $\gamma=2^{-1/\tau}$ for a half-life of $\tau$ tokens. For $\tau=32$, $\gamma\approx0.9786$. |
| `--fipo_alpha` | `1.0` | Reduce the influence scale toward zero for weights closer to one. |
| `--fipo_kl_mode` | `k1` | Use `k1` for signed shifts or `k2` / `k3` for nonnegative shifts. |
| `--fipo_clip_low` | `1.0` | Lower $l$ below one to allow downweighting. |
| `--fipo_clip_high` | `1.2` | Raise $h$ to allow larger boosts. |
| `--fipo_max_future_kl` | `20.0` | Limit the magnitude $M$ of the scaled shift before exponentiation. |
| `--fipo_dual_clip` | `3.0` | Lower $c>1$ to cap negative-advantage losses sooner and exclude more shifts. |
| `--fipo_safety_threshold` | `2.0` | Lower the ratio threshold to apply the safety clamp more often. |
| `--fipo_safety_min_weight` | `0.8` | Set the safety floor $w_{\min}$ between zero and one. |
| `--fipo_chunk_size` | `128` | Smaller blocks use less temporary memory. The discount horizon stays the same. |

When constructing `GRPOExperimentConfig` in Python, set either influence bound, the dual clip, or the
safety threshold to `None` to disable it. The CLI accepts numeric overrides for these flags.
Disabling dual clipping removes the loss cap and lets every response token contribute to future KL.

Both trainers average metrics over response tokens across ranks in the final epoch of each step.
`fipo/future_kl_avg` and `fipo/influence_weight_avg` track the
discounted shift and final weight. `fipo/participating_frac` counts contributors and `fipo/safety_keep_ratio`
counts tokens that avoided the safety clamp. `fipo/clipfrac_avg` measures influence clipping before safety,
while `fipo/dual_clipfrac_avg` counts negative-advantage losses that strictly exceeded the cap.

---



## `grpo_fast.py`

This implementation has the following features:

- Uses packing techniques to speed up the training process, inspired by [Open-Reasoner-Zero/Open-Reasoner-Zero](https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero)
- Uses a thread-based approach to parallelize the training and inference processes, based on [Asynchronous RLHF](https://arxiv.org/abs/2410.18252).
- Uses a data preparation thread to prepare the data for the training process.

In simpler tasks, we see 2x faster training, and even 10x faster for more complex tasks. With `grpo_fast.py`, we can run crank up `number_samples_per_prompt` and train on really large batch sizes.

It implements additional optimizations:

* `grpo_fast.py` also implements an optimization to skip zero gradient batches. If we solve a prompt 100% correct or 0% correct, the std of the group is 0. So `adv = (score - score.mean()) / (score.std + 1e-5) = 0 / 1e-5 = 0`, causing 0 gradients. `grpo_fast.py` will skip these batches before packing the sequences.

![](grpo/grpo_fast_gradient.png)

Figure taken from [this discord thread by @the_real_jrb](https://discord.com/channels/1179127597926469703/1208183216843005962/1357712190957682839)

* `grpo_fast.py` only applies the verification reward if the format reward is enabled (via `--additive_format_reward False` by default). See ([allenai/open-instruct/pull/659](https://github.com/allenai/open-instruct/pull/659)). A direct additive format reward is undesirable. In GRPO, the scale of the rewards is not relevant due to group normalization. For example, a group of [0, 0, 0, 0, 10], [0, 0, 0, 0, 11], [0, 0, 0, 0, 1] reward will have the same advantage.

Now imagine there are cases where the model generates a really long response (8k) gen length, but only get the format reward right, GRPO will push up the probs for this long response even though the response is not really correct. As a result, when using the format reward directly, we see the response length of unsolved prompts to fluctuate significantly, causing stability issues.

![](grpo/additive_format_reward.png)

### Debug Scripts

| Script | Scale | Launch |
|--------|-------|--------|
| `scripts/train/debug/grpo_fast.sh` | 1 GPU, local | `bash scripts/train/debug/grpo_fast.sh` |
| `scripts/train/debug/grpo_fast_3_gpu.sh` | 3 GPUs (2 train, 1 inference), local | `bash scripts/train/debug/grpo_fast_3_gpu.sh` |
| `scripts/train/debug/grpo_integration_test.sh` | 1 GPU, Beaker | `./scripts/train/build_image_and_launch.sh scripts/train/debug/grpo_integration_test.sh` |

`grpo_fast.py` accepts the same flags as `grpo.py`. See the [Key Flags table above](#key-flags).

### Reproduce `allenai/Llama-3.1-Tulu-3.1-8B` (1 Nodes)

You can reproduce our `allenai/Llama-3.1-Tulu-3.1-8B` model by running the following command:

```bash
bash scripts/train/tulu3/grpo_fast_8b_single_node.sh
```

???+ info

    Here the `grpo_fast.py` actually use 6 GPUs for training and 2 GPUs for inference, so it's using less hardware but runs faster than the legacy `grpo_vllm_thread_ray_gtrl.py` which used 2 nodes (12 GPUs for training and 4 GPUs for inference).


![grpo_tulu3_8b](grpo/tulu3.1_8b_grpo_fast.png)
![grpo_tulu3_8b_time](grpo/tulu3.1_8b_grpo_fast-time.png)

??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/Tulu3-1-8B-GRPO-Fast--VmlldzoxMTk0NzcwOA" style="width:100%; height:500px" title="Tulu3-8B-GRPO-Fast"></iframe>

???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/tulu3.1_8b_grpo_fast_eval_curve.png)

???+ info

    Based on our internal evaluation, the GRPO model is roughly on par with the original `allenai/Llama-3.1-Tulu-3.1-8B` model, though there are some slight differences. Note that your results may vary slightly due to the random seeds used in the training.

    ![grpo_plot](grpo/tulu3.1_8b_grpo_fast_eval.png)


???+ info

    We haven't quite figured out how to make our internal evaluation toolchains more open yet. Stay tuned!


### (🧪 Experimental) Qwen 2.5 7B GRPO Fast Zero-style

We have

```bash
bash scripts/train/qwen/grpo_fast_7b.sh
```


![grpo_qwen2.5_7B_works](grpo/qwen2.5_7b_grpo_fast_zero.png)
![grpo_qwen2.5_7B_works_time](grpo/qwen2.5_7b_grpo_fast_zero-time.png)


??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/Qwen2-5-7B-GRPO-Fast-Zero--VmlldzoxMjA2NDExMA" style="width:100%; height:500px" title="Qwen2.5-7B-GRPO-Fast-Zero"></iframe>


???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/qwen2.5_7b_grpo_fast_zero_eval_curve.png)

???+ info

    We haven't quite figured out how to make our internal evaluation toolchains more open yet. Stay tuned!




### (🧪 Experimental) Olmo2 7B GRPO Fast Zero-style

We have

```bash
bash scripts/train/olmo2/grpo_fast_7b_zero.sh
```


![grpo_olmo2_7b_zero](grpo/olmo2_7b_grpo_fast_zero.png)
![grpo_olmo2_7b_zero_time](grpo/olmo2_7b_grpo_fast_zero-time.png)

??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/OLMo-2-7B-GRPO-Fast-Zero--VmlldzoxMjA0MjU4MQ" style="width:100%; height:500px" title="OLMo2-7B-GRPO-Fast-Zero"></iframe>

???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/olmo2_7b_grpo_fast_zero_eval_curve.png)


???+ info

    We haven't quite figured out how to make our internal evaluation toolchains more open yet. Stay tuned!


### (🧪 Experimental) Olmo2 13B GRPO Fast Zero-style

We have

```bash
bash scripts/train/olmo2/grpo_fast_13b_zero.sh
```


![grpo_olmo2_13b_zero](grpo/olmo2_13b_grpo_fast_zero.png)
![grpo_olmo2_13b_zero_time](grpo/olmo2_13b_grpo_fast_zero-time.png)

??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/OLMo-2-13B-GRPO-Fast-Zero--VmlldzoxMjA0MjU4Mw" style="width:100%; height:500px" title="OLMo2-13B-GRPO-Fast-Zero"></iframe>

???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/olmo2_13b_grpo_fast_zero_eval_curve.png)


???+ info

    We haven't quite figured out how to make our internal evaluation toolchains more open yet. Stay tuned!




### Training Metrics

`grpo_fast.py` includes the following additional metrics beyond the standard training metrics:


* `other/real_batch_size_ratio`: In GRPO, as we train we actually get smaller and smaller batch sizes. This is because if we solve a prompt 100% correct or 0% correct, the std of the group is 0. So `adv = (score - score.mean()) / (score.std + 1e-5) = 0 / 1e-5 = 0`, causing 0 gradients. This metric is the ratio of the samples that have gradients vs the total number of samples,
* `other/packed_ratio`: The ratio of the packed sequences vs the total number of sequences. The lower the ratio, the more efficiently we have packed the sequences. E.g., if we have 100 sequences and the ratio is 0.1, it means we only have to do 10% of the forward passes than if we didn't pack.


### Reproduce `allenai/Llama-3.1-Tulu-3.1-8B` (2 Nodes)

These results were produced with the legacy [`grpo_vllm_thread_ray_gtrl.py`](https://github.com/allenai/open-instruct/blob/745bf58d321c/open_instruct/grpo_vllm_thread_ray_gtrl.py) script, which has since been removed. The experiments were run at commit [`745bf58d321c`](https://github.com/allenai/open-instruct/tree/745bf58d321c). They are preserved here for historical reference. See the [original launch script](https://github.com/allenai/open-instruct/blob/745bf58d321c/scripts/train/tulu3/grpo_8b.sh) for the launch command.

![grpo_tulu3_8b](grpo/tulu3.1_8b_grpo.png)
![grpo_tulu3_8b_time](grpo/tulu3.1_8b_grpo-time.png)


??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/Tulu3-1-8B-GRPO--VmlldzoxMTkyNzc2MA" style="width:100%; height:500px" title="Tulu3-8B-GRPO"></iframe>


???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/tulu3.1_8b_grpo_eval_curve.png)


???+ info

    Based on our internal evaluation, the GRPO model is roughly on par with the original `allenai/Llama-3.1-Tulu-3.1-8B` model, though there are some slight differences. Note that your results may vary slightly due to the random seeds used in the training.

    ![grpo_plot](grpo/tulu3.1_8b_grpo_eval.png)


### Reproduce `allenai/OLMo-2-1124-7B-Instruct` but better (2 Nodes)

These results were produced with the legacy [`grpo_vllm_thread_ray_gtrl.py`](https://github.com/allenai/open-instruct/blob/745bf58d321c/open_instruct/grpo_vllm_thread_ray_gtrl.py), which has since been removed. See the [deleted script](https://github.com/allenai/open-instruct/blob/745bf58d321c/scripts/train/olmo2/grpo_7b.sh) for the original launch command.

![grpo_olmo2_7b](grpo/olmo2_7b_grpo.png)
![grpo_olmo2_7b_time](grpo/olmo2_7b_grpo-time.png)

??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/OLMo-2-7B-GRPO--VmlldzoxMTkyNzc1OA" style="width:100%; height:500px" title="OLMo2-7B-GRPO"></iframe>

???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/olmo2_7b_grpo_eval_curve.png)


???+ info

    Based on our internal evaluation, the GRPO model actually outperforms the original `allenai/OLMo-2-1124-7B-Instruct` model. This is mostly because the original `allenai/OLMo-2-1124-7B-Instruct` was trained with PPO, which may suffer from not using a outcome reward model to initialize the value model (since it uses a genreal RM to initialize the value model). Note that your results may vary slightly due to the random seeds used in the training.

    ![grpo_plot](grpo/olmo2_7b_grpo_eval.png)




### (🧪 Experimental) Qwen 2.5 7B Zero-style

These results were produced with the legacy [`grpo_vllm_thread_ray_gtrl.py`](https://github.com/allenai/open-instruct/blob/745bf58d321c/open_instruct/grpo_vllm_thread_ray_gtrl.py), which has since been removed. See the [deleted script](https://github.com/allenai/open-instruct/blob/745bf58d321c/scripts/train/qwen/grpo_7b.sh) for the original launch command. Training was done on [ai2-adapt-dev/math_ground_truth_zs](https://huggingface.co/datasets/ai2-adapt-dev/math_ground_truth_zs) starting from a base model, similar to [DeepSeek R1](https://arxiv.org/abs/2501.12948).

![grpo_qwen2.5_7B_works](grpo/qwen2.5_7b_grpo_zero.png)
![grpo_qwen2.5_7B_works_time](grpo/qwen2.5_7b_grpo_zero-time.png)


??? note "👉 Tracked WandB Experiments (Click to expand)"

    <iframe loading="lazy" src="https://wandb.ai/ai2-llm/open_instruct_public/reports/Qwen2-5-7B-GRPO-Zero--VmlldzoxMjA0MjY5OA" style="width:100%; height:500px" title="Qwen2.5-7B-GRPO-Zero"></iframe>

???+ info

    Below are some learning curves for the evaluation metrics during training. Basically, ifeval, gsm8k, and math:flex all go up.

    ![grpo_plot](grpo/qwen2.5_7b_grpo_zero_eval_curve.png)


???+ info

    We haven't quite figured out how to make our internal evaluation toolchains more open yet. Stay tuned!


### Training Metrics

During training, the following metrics are logged:


* `episode`: the global episode number training has gone through (e.g., `3000` means we have trained on 3000 data points already -- in the case of RLVR that is prompts, which can repeat)
* `lr`: the current learning rate
* `epoch`: the fraction or multiple of the epoch (e.g., `2.7` means we have trained on the dataset for 2 epochs and 70% of the third epoch)
* `objective/kl`: the KL divergence between the current policy and the reference policy (sum of the KL divergence of each response token)
* `objective/scores`: the scores of the current response, rated by a combination of reward model and other rewards (e.g., R1 style format reward, verifiable reward, etc.)
* `objective/rlhf_reward`: the RLHF reward, which is `objective/scores` - `beta` * `objective/kl`
* `objective/non_score_reward`: `beta` * `objective/kl`
* `objective/entropy`: the entropy of the current policy
* `objective/loss`: the GRPO loss
* `objective/kl2`: the second variant of KL divergence used in the training process, calculated similarly to `objective/kl`
* `objective/kl3`: the third variant of KL divergence used in the training process, providing additional insights into policy divergence
* `objective/scores_mean`: the mean of the scores of the current response, providing an average measure of response quality
* `objective/reward_std`: the standard deviation of the rewards, indicating the variability in the reward distribution
* `objective/verifiable_correct_rate`: the rate at which responses are verifiably correct, providing a measure of response accuracy
* `loss/policy_avg`: the average policy loss, indicating the mean loss incurred during policy updates
* `policy/approxkl_avg`: the average approximate KL divergence, used to monitor policy stability
* `policy/clipfrac_avg`: the average fraction of updates where the policy was clipped, indicating how often clipping occurs
* `policy/entropy_avg`: the average entropy of the policy, providing a measure of policy randomness
* `time/from_scratch`: the time taken to train the model from scratch
* `time/training`: the time taken to do one training step
* `val/sequence_lengths`: the length of the sequences in the generated responses
* `val/num_stop_token_ids`: the number of stop tokens in the generated responses
* `val/ratio`: the mean ratio of the new policy to the old policy, used to assess policy updates
* `val/ratio_var`: the variance of the ratio of the new policy to the old policy, indicating the variability in policy updates
* `val/stop_token_rate`: the rate at which stop tokens appear in the responses, providing a measure of response termination
* `val/format_scores`: the mean format scores, indicating the quality of response formatting (only logged if `add_r1_style_format_reward` is enabled)
* `other/real_batch_size_ratio`: In GRPO, as we train we actually get smaller and smaller batch sizes. This is because if we solve a prompt 100% correct or 0% correct, the std of the group is 0. So `adv = (score - score.mean()) / (score.std + 1e-5) = 0 / 1e-5 = 0`, causing 0 gradients. This metric is the ratio of the samples that have gradients vs the total number of samples,
* `other/packed_ratio`: The ratio of the packed sequences vs the total number of sequences. The lower the ratio, the more efficiently we have packed the sequences. E.g., if we have 100 sequences and the ratio is 0.1, it means we only have to do 10% of the forward passes than if we didn't pack.





## Acknowledgements

We would like to thank the following resources for GRPO theory:

- [DeepSeek R1](https://arxiv.org/abs/2501.12948)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300)
- [Asynchronous RLHF](https://arxiv.org/abs/2410.18252)

We would like to thank the following resources for GRPO implementation and Ray usage:

- [Packing Techniques](https://huggingface.co/blog/sirluk/llm-sequence-packing)
- [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)
- [Open-Reasoner-Zero/Open-Reasoner-Zero](https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero)


We would like to thank the following projects for general infrastructure:

- [vLLM](https://github.com/vllm-project/vllm)
- [Ray](https://github.com/ray-project/ray)
- [DeepSpeedAI/DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- [HuggingFace/Transformers](https://github.com/huggingface/transformers)
