# TPU SFT traps and meshes

Each trap trained silently on wrong data or a wrong model before it was found. The entry point is the [TPU SFT guide](../tpu_sft_guide.md).

## Traps

- **Dropped EOS targets.** Olmo tokenizers have `bos == eos`, and MaxText's target shift ignored BOS targets, so SFT
  never learned to stop while the loss looked fine. Fixed in the Olmo 3.5 images and in the Olmo 3 image from
  `e259ed61-pdd67f71d`. Check P(EOS) after an answer on any new pipeline.
- **YaRN.** Olmo 3 applies YaRN to full-attention layers only. Unpatched MaxText also applies it to sliding-window
  layers, which costs +0.1 nats/token at the start. Fixed in the image.
- **Vocab padding.** 100,278 isn't divisible by tensor parallelism. Zero-padding to 100,352 is wrong (+3.2 nats/token).
  Replicate the vocab axis instead: `logical_axis_rules=[['vocab',[]],['activation_vocab',[]]]`.
- **Olmo 3 tokenizer.** `allenai/olmo-3-tokenizer-instruct-dev` loads as `GPT2Tokenizer` under transformers 5 and drops
  the pre-tokenizer. Train with a `PreTrainedTokenizerFast` save.
- **KDA miscompile on v4.** Slicing a reshape inside the sub-block inverse dropped a column offset on TPU only (CPU was
  correct). Fixed in maxtext 9f55e7b6 (in the image). Kernel rewrites need a TPU-vs-exact-scan check, not only a CPU one.
- **MoE buffer.** Fully dropless runs out of HBM at 64K. `ragged_buffer_factor=2.5` drops nothing as long as
  `REQUIRED_RBF` stays below it.
- **Restore OOM.** r2's image replicates the expert Adam moments on restore and runs out of HBM. Use the
  restore-fix image for Olmo 3.5 Tiny; dense Olmo 3 7B has no expert moments and does not need it.
- **Data order depends on slice shape.** Batches are packed per data host, so a different host count gives a
  different, still valid, data order. Keep every arm of a comparison, and its control, on the same slice shape.
- **Context parallelism with load balancing gives a wrong forward.** With `ici_context_parallelism` > 1 and MaxText's
  default `context_parallel_load_balance=True`, dense Olmo 3 7B's step-1 CE on a fixed packed batch was off by +0.39
  (cp4) and +1.98 (cp8) against an HF forward; cp4 with `context_parallel_load_balance=False` matches it (0.919794 vs
  0.919799). The suspected cause, from the code, is that the SFT input path never applies the load-balancing reorder
  that attention then assumes; upstream confirmation is pending. Turn load balancing off, and check step-1
  `LOSS-PARTS` CE against an HF forward of the same batch before trusting any new mesh. The recipe's
  `olmo35-ep-as-cp` uses the expert axis rather than `ici_context_parallelism`; on Olmo 3.5 tiny its step-1 CE
  matched an HF forward of the same 64 rows (1.077855 vs 1.077850).
- **`enable_checkpointing=false` fails on TPU.** MaxText initializes `jax.distributed` on TPU only when checkpointing
  is on, and Tunix builds its Orbax checkpoint manager regardless, so the run dies at trainer setup with
  `Distributed system is not available`. For a short test, keep checkpointing on with a `checkpoint_period` it never
  reaches, set `STEPS` above the test, and deactivate the workload once the steps you need are logged: Tunix saves the
  full state when `train()` returns (Tunix's README), ~870 GB for Olmo 3.5 small (the pretraining hero).
- **Keep the first failure of a gate run.** A JobSet restart deletes the failed pods and their logs. Render test
  JobSets with `maxRestarts: 0` (patch `/spec/failurePolicy/maxRestarts` to 0; `k8s/instruct-sft-4x4x8/` shows the patch, with value 3) and save the failing pods' logs before cleanup.
- **Zero steps, exit 0.** `train_sft` exits 0 with no steps when the data iterator fails. The launcher's step guard
  catches it; keep that guard.
- **KDA all-gathers on a new mesh.** Under `olmo35-cp-ep` on the `8x8x8`, the KDA chunk scan's inputs and states were
  sharded on the chunk axis, so XLA all-gathered them inside every scan iteration: 97.6% of a 475 s step. Logical
  constraints in `_delta_rule_chunked_subblock` (abhishekraok/maxtext c5f1251d) bring the step to 3.33 s. CPU runs never
  show in-loop gathers, so profile one TPU step with xprof before trusting a new mesh. On Olmo 3.5 small, the pretraining hero (40 layers, f32 KDA
  state), two more gathers made the compile need 43.7 GB of HBM: the per-chunk readout gathered every chunk's states over
  heads and value dim, and the reshard of q/k/v from (context, expert) on the sequence gathered the full `[B, T, H, dv]`.
  Constraining the readout to the chunk axis and resharding in two steps (abhishekraok/maxtext e43a7ee3, image suffix
  `-ks5932379d`) compiles, with 1.62 GiB per chip after init.
- **Compile-time HBM.** At 64 rows on the `8x8x8`, `ragged_buffer_factor=4.0` failed to compile (HLO temporaries
  32.17 GB vs 31.75 GB of HBM); 3.0 compiles, and the runs peaked at 2.39-2.84.
- **`shard_optimizer_over_data` does nothing under Tunix.** Small at data 8 x context 8 x expert 8 still held 12.69 GiB
  per chip after trainer init (1.62 GiB at fsdp 16), and its step needed 8 GB more temporaries. Shard parameters and
  optimizer state with fsdp instead.
- **An expert group of 128 chips does not compile.** `olmo35-cp-ep` maps experts to context x expert; at context 16 x
  expert 8, XLA fails with `Assigned barrier is not acceptable for opcode: ragged-all-to-all`. Keep context x expert at
  64 or below (hero uses expert 64).
- **An HBM OOM at compile names its buffers only in libtpu's log.** The pod log gives the total;
  `/tmp/tpu_logs/tpu_driver.ERROR` in the container lists the largest buffers and the ops that made them. Copy it out
  in the launcher's EXIT trap, since it dies with the pod.
- **Narrowed mounts hide `scratch/`.** Overlays mount only `data/` and `tokenizers/`, so a launcher reading
  `/mnt/post-training/scratch/...` finds no file and its pods exit at startup. Add a read-only gcsfuse volume for that
  folder alone (`only-dir=post-training/scratch/<dir>`, mounted at the same path), never all of `post-training/`.
- **GCS egress quota.** Two big slices loading the base checkpoint at once hit `google_egress_bandwidth` (us-central2)
  and failed at startup. Stagger big-slice launches.
- **The control host is a single point of failure.** Watchers and log tailers die with the host they run on (a Beaker
  session lost its node on 2026-10-16). Keep any record a rule depends on in a source that survives it.
- **hostNetwork.** The image's libtpu forms a multi-host slice only on the host network. Keep `hostNetwork: true` and
  `dnsPolicy: ClusterFirstWithHostNet`.
- **`pgrep -f` / `pkill -f` inside `bash -c`** match their own command line: loops never end and kills hit the caller.
  Use PIDs.

## Changing the recipe

- **Other slice sizes and meshes.** `olmo35-ep-as-cp` puts one 64K row on 8 chips (KDA's 8 heads). Measured on Olmo 3.5
  tiny with 65,536-token rows:

  | slice | mesh | rows/step | s/step | tokens/s/chip | status |
  |---|---|---|---|---|---|
  | `4x4x8` | `olmo35-ep-as-cp`, fsdp 16 x expert 8 | 16 | 3.94 | 2,080 | r2 and A0'; the recipe |
  | `8x8x8` | `olmo35-ep-as-cp`, fsdp 64 x expert 8 | 64 | 4.28 | 1,910 | H078's 4x batch; `ragged_buffer_factor=3.0`; 1,887 tokens/s/chip without the shim, see [Cost](cluster.md#cost-per-slice) |
  | `8x8x8` | `olmo35-cp-ep` + c5f1251d | 16 | 3.33 | 620 | runs, but numerics differ from the `4x4x8` (#1933) |
  | `8x8x16` | `olmo35-cp-ep`, fsdp 64 x context 2 x expert 8 | 64 | - | - | never reached step 1 (egress quota, then a TPU core halt); shape no longer in the cluster |

  Olmo 3.5 small (hero step58000, 72.6B total, 4.1B active) on the `8x8x8`, 16 rows of 65,536 tokens, `olmo35-cp-ep`
  fsdp 16 x context 4 x expert 8, `remat_policy=full`, image `-ks5932379d`: 6.5 s/step, 315 tokens/s/chip. At
  `ragged_buffer_factor=3.0` it dropped 1.1% of routed assignments (up to 9.2% in one layer); dropping none would need `ragged_buffer_factor` up to 8.5 in the worst layer.

  Each mesh was picked to keep r2's per-device layout. A short sweep on the `8x8x8` on 2026-11-05 (up to 20 steps per
  config, profiler off, median of steps from 3) found one faster split, but no tiny config ran reliably finite there:

  | tiny, 64 rows, change from the recipe | s/step | tokens/s/chip | result |
  |---|---|---|---|
  | none (fsdp 64 x expert 8) | 4.24 | 1,934 | ~3.6% MFU (TFLOP/s/device ÷ 275) |
  | data 8 x fsdp 8 x expert 8 | 3.93-3.95 | 2,073-2,085 | +7-8%; NaN at step 13 in one run, finite to step 20 in its repeat |
  | data 4 x fsdp 16 x expert 8 | - | - | NaN at step 3 |
  | `num_vocab_tiling=4` (from 16) | 4.15 | 1,972 | NaN at step 10 |
  | async collective-fusion `LIBTPU_INIT_ARGS` | 4.24 | 1,930 | no gain |
  | 128 rows (per-device batch 0.25) | - | - | compile OOM (33.8 of 31.75 GB) |
  | data 16 or 32 | - | - | OOM |

  - Small's config is the only one that fits in HBM; other meshes, remat policies and vocab tiling ran out of memory.
    The collective-fusion flags left it at 6.47 s/step; every fourth step takes ~7.4 s.
  - libtpu on v4 rejects `--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true` ("not supported" outside
    Viperlite); the rest of that flag set loads.
  - Tiny's loss went NaN in 5 of 8 runs on this slice, between steps 3 and 13. The cause is the libtpu flag
    `--xla_tpu_enable_async_ragged_all_to_all=true`, which the overlays set until 2026-11-06: it hands one MoE router
    gate's backward an unwritten buffer, giving ~1e33 gradient elements while the forward loss is unchanged, and
    clipping then zeroes that step's update. Without it, the failing configs ran 10 of 10 steps finite. On a `4x4x8` it
    did not fire: H161's hero and both H190 seeds (~99k steps) have no pre-clip `train/grad_norm` above 1e3 after
    step 4.

  Speedups beyond these need code changes. Any other slice or mesh needs its own same-slice control.
- **Comparing against a GPU result.** TPU and GPU runs of the same recipe differ in data order and numerics. Compare
  TPU arms with a TPU control on the same slice shape.
