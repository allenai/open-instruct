# Olmo 3.5 Tiny SFT on a `4x4x8` (MaxText + Tunix)

Olmo 3.5 tiny (`olmo35-tiny`, the 4T EMO base, called "small" before 2026-11) on Dolci-Think with H045's recipe, on **one TPU v4 `4x4x8` slice (128 chips)** of
the `gke-tpu-v4` cluster, through MaxText + Tunix.

Measured cost and outcome: 11,768 steps of 16 × 65,536 tokens at a median 3.94 s/step, 13.5 h wall clock from submit
to the last step. The loss matches H045's GPU runs (parity windows in [open-instruct#1933](https://github.com/allenai/open-instruct/issues/1933)). The GPU recipe takes 5 h 54 m on
2×8 H100, so the TPU path is slower per run. Its advantage is capacity: three of these runs fit at once without
touching Beaker.

The recipe is `scripts/tpu/maxtext/k8s/olmo35-sft-4x4x8/`.
Its `kustomization.yaml` header records why each setting is what it is; read it before editing. Olmo 3 7B has its
own overlay, `k8s/instruct-sft-4x4x8/`; its base `k8s/olmo3-sft/` targets a `2x2x4` slice, which no longer exists. `scripts/tpu/maxtext/README.md` lists the MaxText patches.

## Example runs

| Run | What it is |
|---|---|
| `olmo35-sft-h045-tpu-full-r2` | This recipe, verbatim: the TPU replica of the ledger's H045 anchor (arm `anchor-emo-olmo35-tpu`). 0 restarts, final CE 0.9245. HF export: `/weka/oe-adapt-default/abhishekr/tpu-posttrain/hf/olmo35-sft-h045-tpu-full-r2-step11768`. |
| H067, H072 (olmo-post-training-ledger) | The same recipe with other data: arms, seeds, resumes and their checks are recorded in those hypothesis files and in [open-instruct#1976](https://github.com/allenai/open-instruct/issues/1976) and [#1977](https://github.com/allenai/open-instruct/issues/1977). |

## 1. Image

```
us-docker.pkg.dev/ai2-olmo/olmo/maxtext-posttrain:51f8cc4b-p907d86f3-rfb46e215e
```

This tag is r2's image (`51f8cc4b-p907d86f3`, built from `image-olmo35/`) plus `image-olmo35-rf/`. That patch adds a
fix for resuming from a checkpoint (without it, restore runs out of HBM) and batch-hash logging. Training numerics are
unchanged: a replay produced bit-identical CE and 9,952 of 9,952 equal batch hashes. This is the default image for the
recipe above. The optional [pooled resume image](#6-checkpoints-preemption-and-resume) includes additional patches;
its parity checks compare against its own base image. The Olmo 3 image (`e259ed61-pdd67f71d`; its patch is listed in
`scripts/tpu/maxtext/README.md`, What the patch fixes) is built by `image/build.sh <maxtext commit>`.

To build a new image, run `build.sh` from any host with `gcloud` (a Beaker session works). Cloud Build carries the context base64-encoded inside the build
config. Builds use Cloud Build's default service account. Set `BUILD_SERVICE_ACCOUNT` to a full
`projects/<project>/serviceAccounts/<email>` resource only when the caller is authorized to use that account.

## 2. Base checkpoint

The loader reads an Orbax parameter tree (`…/0/items`) from GCS.

- **Olmo 3.5 (OLMo-core distcp).** This runs in two stages, on CPU:

  ```bash
  python scripts/tpu/maxtext/olmo35/dump_olmocore_masters.py <step dir> <masters dir>              # needs olmo_core
  python scripts/tpu/maxtext/olmo35/convert_olmocore_to_maxtext.py <step dir> <masters dir> <out>   # needs maxtext
  gcloud storage cp -r <out>/0 gs://ai2-olmo-dev/post-training/checkpoints/<name>/
  ```

  It keeps OLMo-core's padded 100,352 vocabulary, whose padded rows were trained. The 4T EMO base is already at
  `gs://ai2-olmo-dev/post-training/checkpoints/olmo35-small-4t-emo-step5961/0/items` (named before the small→tiny
  rename; it is the tiny base).
- **Olmo 3.5 small (MaxText pretraining checkpoint).** No conversion: point `LOAD_PARAMETERS_PATH` at the run's
  `checkpoints/<step>/items` with `scan_layers=False`, since the hero saves unscanned layers. It restores in ~94 s on
  the `8x8x8`, also with fewer layers (`base_num_decoder_layers=16`) for a memory probe.
- **Olmo 3 (HF).** Use MaxText's converter with `model_name=olmo3-7b`. `olmo3-7b-pt` has no YaRN, so it is wrong for
  the 1025 base.

  ```bash
  JAX_PLATFORMS=cpu python -m maxtext.checkpoint_conversion.to_maxtext model_name=olmo3-7b base_output_directory=<out> \
    scan_layers=True use_multimodal=false hardware=cpu skip_jax_distributed_system=true \
    checkpoint_storage_use_zarr3=1 checkpoint_storage_use_ocdbt=1 --hf_model_path=allenai/Olmo-3-1025-7B --save_dtype=bfloat16
  ```

**Check any new conversion numerically** against the source model before training on it. Key and shape checks pass on
broken conversions.

## 3. Data and tokenizer

MaxText streams parquet files. Its shuffle only permutes files and mixes a small buffer, and hub shards are grouped by
source, so shuffle globally first. `olmo35/build_full_dolci_think.py` (Olmo 3.5) and `data/build_full_dolci.py`
(Olmo 3) write N shuffled shards from one dataset revision and use the standard HF cache settings. Pin the input with
`--revision <dataset commit>`, or use `--data-files '<local parquet glob>'` for local files; the output directory must be
new or empty. Upload the shards to `gs://ai2-olmo-dev/post-training/data/<name>/`. Ledger experiments shard each
arm and seed into 512 files with `experiments/h067/shard.py` in olmo-post-training-ledger.

The tokenizer is a directory on the bucket. For Olmo 3.5, `olmo35/tok_oi35.py` saves H045's tokenizer and template
(`allenai/dolma2-tokenizer-olmo35` @8b971706, using its bundled template). For Olmo 3, save
`PreTrainedTokenizerFast.from_pretrained("allenai/olmo-3-tokenizer-instruct-dev")` (see [traps](traps.md#traps)).

Plain-text rows (long-context replay documents) need `scripts/tpu/maxtext/image-olmo35-dr/`: a conversation of exactly
one `{"role": "document"}` message is tokenized without the chat template, gets one EOS and is trained on every token
([1e612a76 → 1e23ebbc](https://github.com/abhishekraok/maxtext/compare/1e612a76e2e50e0ce86ef7b7280353248c3e0520...1e23ebbc88059cfdd062655a9d7e1911de9afe06));
chat rows tokenize as before. Other images do not special-case the role. It is built on the same `...-dc88c6c7ea`
base as the pooled image in section 6, not on top of it, so `MAXTEXT_SFT_TEMPLATE_WORKERS` does nothing there:

```text
us-docker.pkg.dev/ai2-olmo/olmo/maxtext-posttrain:51f8cc4b-p907d86f3-rfb46e215e-bs3ec936c3-dc88c6c7ea-dra35420de
```

## 4. Launch

Copy `k8s/olmo35-sft-4x4x8/` to a new directory. Then rename the JobSet and both ConfigMaps (in `jobset.yaml` and
`kustomization.yaml`) to a new unique name, and edit the env block:

| Variable | Meaning |
|---|---|
| `RUN_NAME`, `OUTPUT_DIR` | Checkpoints go to `$OUTPUT_DIR/$RUN_NAME/checkpoints/<step>/`. |
| `LOAD_PARAMETERS_PATH`, `TOKENIZER_PATH`, `TRAIN_FILES` | Step 2 and step 3 outputs (`/mnt/post-training/...` = `gs://ai2-olmo-dev/post-training/...`). |
| `TOTAL_DEVICES`, `GLOBAL_BATCH`, `PER_DEVICE_BATCH` | 128 chips × 0.125 = 16 sequences per step, with no gradient accumulation. The launcher derives accumulation and fails if the numbers don't divide. |
| `SEQ_LEN` | 65,536. Tokens per step = `GLOBAL_BATCH × SEQ_LEN`. |
| `STEPS`, `LR_SCHEDULE_STEPS` | Steps trained, and the horizon the LR decays over (warmup `WARMUP_FRAC` of it). Set `STEPS` below the horizon to run the start of a longer recipe, e.g. for a loss-parity check. |
| `NUM_EPOCH` | Passes the stream holds. `STEPS` decides what is trained; a pass shorter than `STEPS` repeats data. |
| `EXTRA_ARGS` | MaxText flags. The mesh is `custom_mesh_and_rule=olmo35-ep-as-cp ici_fsdp_parallelism=16 ici_expert_parallelism=8`: batch over FSDP, and the expert axis doubles as context parallelism outside the MoE. `checkpoint_period` and `max_num_checkpoints_to_keep` set what is saved. |
| `images: newTag` | The image tag from step 1. |

```bash
kubectl --context gke_ai2-olmo_us-central2-b_gke-tpu-v4 apply -k <your overlay dir>
kubectl -n olmo get workloads              # ADMITTED True = it has a slice
kubectl -n olmo get jobset <name>          # TERMINALSTATE, RESTARTS, SUSPENDED (a hero preemption suspends it)
kubectl -n olmo get pods -l jobset.sigs.k8s.io/jobset-name=<name>
```

To stop a run, deactivate its Kueue workload:
`kubectl -n olmo patch $(kubectl -n olmo get workloads -o name | grep "/jobset-<name>-") --type merge -p '{"spec":{"active":false}}'`.
Setting the JobSet's `spec.suspend` does nothing while Kueue has it admitted: Kueue resets it, and a watcher that
relied on it left a run training on the `8x8x8` for 4.5 h after its stop rule fired.

Startup takes ~35 min: the 32 pods start a few minutes after admission, then the model compiles and the first step runs. `k8s/watch_jobset.sh <jobset> <run> [max minutes]`
saves every pod's log when the JobSet ends. Pod logs vanish once the JobSet is deleted
or restarted, so save them before either.

Give a production JobSet no job deadline, or one at least 1.5x its projected wall time (startup plus steps x mean
seconds per step). An `activeDeadlineSeconds` kept from a preflight overlay ends the run with `DeadlineExceeded` and no final save.

## 5. Read the loss

Read the step loss only from the `LOSS-PARTS step=N ce=… moe_lb=… z=… tokens=…` line, which one pod logs. Each pod's
`completed step: N, … loss:` line is that pod's own value: on one step the 32 pods ranged 1.28–1.68. Compare `ce=`
with H045's `train/CE loss`, never Tunix's `loss`, which adds the MoE load-balancing and z-losses.

A healthy Olmo 3.5 run: `REQUIRED_RBF` (the MoE buffer factor that would have dropped no token) stays below the
configured `ragged_buffer_factor=2.5`. r2's maximum was 2.24.

`REQUIRED_RBF` is logged every step by JAX process 0 only, and that is often not pod `slice-0-0`: find the pod whose log
has it. Kubelet keeps about 700 steps of each pod's log, and the agent service account cannot read Cloud Logging. So
if a rule needs every step's value, stream that pod with `kubectl logs -f` from step 1. A watcher polling
`kubectl logs` every 5 minutes lost 14 steps at one rotation (H078 bb4-lr1e4-s0), and the run had to be relaunched.

## 6. Checkpoints, preemption and resume

- `enable_checkpointing=true` is required even if you want no checkpoints. Without it, `jax.distributed` is never
  initialised on multi-host TPU and Tunix crashes.
- Tunix always saves the final step. An Olmo 3.5 checkpoint with optimizer state is ~137 GB. Agents delete nothing on
  GCS; ask the run's owner.
- After a preemption, JobSet restarts the run from the last checkpoint, on the same overlay. A resume replays the data
  pipeline to the restored step at ~1.4 s per skipped batch (measured on Olmo 3.5 Tiny), which is hours late in a run.
  Resume Olmo 3.5 Tiny only on the restore-fix image (step 1), or a derivative that includes that fix, such as the
  pooled image below. Dense Olmo 3 7B resumes on its own image, `e259ed61-pdd67f71d`; its skip cost is not measured.

`scripts/tpu/maxtext/image-olmo35-fs/` adds an optional spawned worker pool for the SFT chat-template map. The
published image is:

```text
us-docker.pkg.dev/ai2-olmo/olmo/maxtext-posttrain:51f8cc4b-p907d86f3-rfb46e215e-bs3ec936c3-dc88c6c7ea-fse2555fa0
```

It includes the restore fix and these MaxText fork changes:

| Image layer | Fork revisions | Changes |
|---|---|---|
| `bs3ec936c3` | [c469d980 → 736b296c](https://github.com/abhishekraok/maxtext/compare/c469d980f94f7d3571e5c0731f7af9bdb9d59cd2...736b296c50a2bfbcc9a44e9b4ad9abf37993ffed) | Big-slice mesh support, KDA sharding constraints, and optional r2 data-order emulation. |
| `dc88c6c7ea` | [736b296c → 1e612a76](https://github.com/abhishekraok/maxtext/compare/736b296c50a2bfbcc9a44e9b4ad9abf37993ffed...1e612a76e2e50e0ce86ef7b7280353248c3e0520) | Optional MoE dropped-token logging, including the dropless fallback correction. |
| `fse2555fa0` | [1e612a76 → e0e1c2a9](https://github.com/abhishekraok/maxtext/compare/1e612a76e2e50e0ce86ef7b7280353248c3e0520...e0e1c2a98c2700a1f606227d275950ac4060763a) | Pooled chat-template map; unset or zero workers keeps the serial map. |

The `bs` and `dc` build recipes are not included here; `build.sh` depends on the published `...-dc88c6c7ea` base.
For a late `4x4x8` resume of a run already using that base, set `images[].newTag` to the part after `:` above and
add `MAXTEXT_SFT_TEMPLATE_WORKERS=32` to your recipe's environment ConfigMap (`configMapGenerator[].literals` in
your copied `kustomization.yaml`, named `olmo35-sft-env` in the `4x4x8` example). Here 32 is the tested worker count
per data-loading process, not a tuned optimum. The pool stays active during training as well as replay; leave it unset for fresh starts and short resumes unless measured
input-pipeline savings justify its ~4-6 min startup cost. Steady-state TPU training gains have not been measured.

Validation against the same `...-dc88c6c7ea` base: 10,000 rows identical on CPU, including file and epoch
boundaries; on TPU, 2,144 of 2,144 batch hashes and steps 61-66 CE equal the serial resume. The CPU map was ~10x
faster, but the 60-step TPU replay took 366 s pooled versus 63 s serial because of startup. Long-resume TPU
throughput is still unmeasured. The checked-in examples use older images (`...-rfb46e215e` or `...-bs3ec936c3`);
these checks do not establish parity when migrating them, since that also adds the layers above. Validate batches
and CE against the run's current image before migrating those runs.

## 7. Export to HF and evaluate

```bash
gcloud storage cp -r gs://ai2-olmo-dev/post-training/runs/<run>/checkpoints/<step>/model_params <local dir>
python scripts/tpu/maxtext/olmo35/export_maxtext_to_hf.py <local dir>/model_params <reference HF dir> <out> \
  --kda-decay <bf16-grid|fp32|decay-fp32> --router-dtype <bf16|fp32>
```

The exporter accepts scanned checkpoints and unscanned checkpoints such as those from the Small `8x8x48` text
SFT overlay. Choose `--kda-decay` based on the KDA weights used in the run's forward pass:

- `bf16-grid`: launched with `MAXTEXT_FORWARD_BF16_ALL_PARAMS=1` (its forward saw every weight rounded to bfloat16).
- `fp32`: a `pre_train.train` run with `kda_conv_in_compute_dtype: false`, whose forward keeps KDA's decay and
  convolution weights in float32.
- `decay-fp32` (the default when the flag is omitted): a forward with float32 `A_log` and `dt_bias` and bfloat16
  convolution weights, i.e. `kda_conv_in_compute_dtype: true` without `MAXTEXT_FORWARD_BF16_ALL_PARAMS`.

Choose the MoE router precision independently. For the Small joint SFT, use `--kda-decay fp32 --router-dtype fp32`:
its training forward keeps the gate kernel in float32. For a forward that rounds the gate (including
`MAXTEXT_FORWARD_BF16_ALL_PARAMS=1`), use `--router-dtype bf16`, the default.

A loader that casts the whole model to bfloat16 rounds the float32 tensors again; olmo-sglang's KDA layer keeps all
five in float32.

The reference directory supplies tensor names, `config.json`, modeling code, tokenizer and chat template. Use an HF
export of the same model with the matching tokenizer and chat template, and choose `<out>` under your own output
location. One existing reference export is H045's:
`/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/hero-sft-4t/runs/h045-anchor-emo-olmo35-s34521/hf_step11768`.
Its `config.json` is the HF model config, unlike the run directory's OLMo-core training config. With the default
`--kda-decay`, the exporter is bit-exact on all 23,441 tensors. For Olmo 3, use `export_hf.sh`, which also takes
the base model's `config.json`, because MaxText's own is wrong.

Evaluate the HF export with olmo-eval on Beaker GPUs, as for a GPU run (see [the GPU guide](../sft_running_guide.md)).
HF Olmo 3.5 needs `fla`, so every pass runs on GPU. Where exports and checkpoints go, and what to keep, is the ledger's
`storage` skill (olmo-post-training-ledger `skills/storage/SKILL.md`).
