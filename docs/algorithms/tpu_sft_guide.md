# Running SFT on TPU

| Model | How | Where it runs |
|---|---|---|
| Olmo 3.5 Small (A4B), the release recipe | one command: `scripts/tpu/maxtext/olmo35-small-sft/train.sh` ([below](#olmo-35-small-in-one-command)) | any TPU slice |
| Olmo 3.5 Tiny, Olmo 3 7B | kustomize overlays: [Tiny recipe](tpu_sft/tiny_recipe.md) | Ai2's `gke-tpu-v4` |

More: [cluster access, layout and cost](tpu_sft/cluster.md), [traps and meshes](tpu_sft/traps.md), and for agents the
[`tpu` skill](https://github.com/allenai/open-instruct/blob/main/.claude/skills/tpu/SKILL.md).

## Olmo 3.5 Small in one command

`train.sh` trains the Olmo 3.5 Small release SFT recipe (C18) on text: MaxText's `pre_train` trainer with
`configs/olmo/olmo35_small_mm_sft_64k.yml`, as the release run used, with its image rows left out. You choose the
data, the base, how many epochs, and how the slice is split. Everything else is the recipe.

| Input | Path |
|---|---|
| Image | `us-docker.pkg.dev/ai2-olmo/olmo/maxtext@sha256:263edba9209b1e4002f485cb35d439ca4c12933c23a9f225a44125d6620b9469` (MaxText `abhishekraok/maxtext@263bc64b` at `/deps`) |
| Base: Small after 256K midtraining | `gs://ai2-olmo-dev/olmo-3p5-maxtext/runs/olmo35-small-mt256k-run9-v4-8x8x48-hero/checkpoints/14105/items` |
| C18's text, packed: two epochs of 530,224 rows of 65,536 tokens | `gs://ai2-olmo-dev/post-training/data/h269-streams/c18` |
| C18's documents before packing (chat parquet, with a README; its "262,144-token rows" are 65,536) | `gs://posttraining-data/olmo3.5/c18` |
| The tokenizer C18 was tokenized with ([Your own data](#your-own-data)) | `gs://ai2-olmo-dev/post-training/tokenizers/olmo35-03c29652-c12rf-promoted` |

The image, base, stream and tokenizer are in Ai2's `ai2-olmo` project; ask Ai2 for read access.

Run it on every host of the slice. Two epochs of C18 at C18's 96 rows a step, on v4's 3,072 chips:

```bash
bash train.sh --stream gs://ai2-olmo-dev/post-training/data/h269-streams/c18 --epochs 2 \
  --base gs://ai2-olmo-dev/olmo-3p5-maxtext/runs/olmo35-small-mt256k-run9-v4-8x8x48-hero/checkpoints/14105/items \
  --output gs://<bucket>/runs --name c18-text-s0 \
  --chips 3072 --mesh "ici_data_parallelism=24 ici_fsdp_parallelism=4 ici_expert_parallelism=32"
```

With xpk, for example:

```bash
xpk workload create --cluster <cluster> --tpu-type <type> --workload c18-text-s0 \
  --docker-image us-docker.pkg.dev/ai2-olmo/olmo/maxtext@sha256:263edba9209b1e4002f485cb35d439ca4c12933c23a9f225a44125d6620b9469 \
  --command "curl -fsSL -o /tmp/train.sh https://raw.githubusercontent.com/allenai/open-instruct/<commit>/scripts/tpu/maxtext/olmo35-small-sft/train.sh && bash /tmp/train.sh <the flags above>"
```

- **What you choose.**
  - `--epochs` sets the steps: floor(epochs × rows per epoch ÷ `--rows`), 11,046 for the command above. The LR
    schedule spans exactly those steps: 3% warmup, then linear to 0.
  - `--rows` is sequences per step, default 96. The LR defaults to 1.8e-4 at 96 rows and 7.3e-5 at 16 (both run);
    other values get 1.8e-4 × sqrt(rows / 96), a rule, not a measured optimum.
  - `--chips` and `--mesh` set the layout (`ici_*` axes; `per_device_batch_size` is `--rows / --chips`). On v4, with
    32 GiB of HBM, a 64K row takes 32 chips (expert 32). 512 chips run data 4 × fsdp 4 × expert 32 at `--rows 16`.
    Chips with more HBM can split a row fewer ways.
  - `--extra` passes further MaxText overrides. `--dry-run` prints the settings and the command.
- **Data order is the stream's, not the slice's.** Step k (from 1) trains the stream's rows (k-1)·rows to k·rows-1,
  numbered from 0 in file order, so runs on different slices see the same batches whenever `--rows` matches.
- **Speed on v4's 3,072 chips:** the release run, with images, took 9.3 s a step. Text-only through this config is
  not yet timed. It may cost nearly as much, because the config sizes the vision encoder's input at 512 crop slots
  a row whether a row holds an image or not; text-only runs on the older Tunix trainer took 5.21 s a step there.
- **Resume** by rerunning the same command with the same `--output` and `--name`; the loader starts at the restored
  step. Rerunning a run that already finished fails at once.
- **W&B:** set `WANDB_API_KEY`. The launcher then installs wandb, which needs PyPI access from every host.
- **On exit,** each host copies its libtpu error log and the tail of its log to `<output>/<name>/host-logs/`, only
  when `--output` is a `gs://` path.

### Before trusting a run on new hardware

1. **Step-1 loss.** Read the loss only from the one `LOSS-PARTS step=N ce=…` line per step; the per-host
   `completed step … loss:` lines differ. Post step 1's `ce` so Ai2 can check it against a Hugging Face forward of
   the same rows: a correct setup agrees within 1e-3.
2. **Same loss on a second layout.** Steps 1–6 on two meshes, with the same base and stream, should agree within 1e-3
   in `ce`. A difference means the layout changes the maths, as context-parallel load balancing did
   ([traps](tpu_sft/traps.md)).
3. **No dropped tokens.** The MoE layers log `REQUIRED_RBF` and `MOE-DROPPED` every step. The recipe allows at most
   1e-4 of routed assignments dropped over the run and no step above 1%. `ragged_buffer_factor` 14 meets that on v4,
   at a cost in HBM, not time. A smaller factor that keeps the budget is fine.
4. **Never set `--xla_tpu_enable_async_ragged_all_to_all`.** On a v4 `8x8x8` it corrupted an MoE router gradient while
   the loss looked normal; the launcher refuses it. `--no-v4-flags` drops the launcher's v4 `LIBTPU_INIT_ARGS` and
   `TPU_MEGACORE`, which other TPU generations may reject.

### Your own data

`prepare.py`, beside `train.sh`, turns chat parquet and an epoch count into a stream, with C18's own tokenization and
packing. It needs CPUs only and runs in this repository's environment:

```bash
gcloud storage cp -r gs://ai2-olmo-dev/post-training/tokenizers/olmo35-03c29652-c12rf-promoted tokenizer
uv run python scripts/tpu/maxtext/olmo35-small-sft/prepare.py --data my-chats/ --epochs 2 \
  --tokenizer tokenizer --output my-stream
gcloud storage cp -r my-stream/steps my-stream/SHA256SUMS gs://<bucket>/my-stream
gcloud storage cp my-stream/MANIFEST.json gs://<bucket>/my-stream  # last: train.sh reads it as "complete"
```

- **Input:** parquet rows with `messages` (`role`, `content`, and optionally `reasoning_content` and `tool_calls`),
  and optionally `tools`, `id` and `source`, as in C18's upload. A chat opens with a system or user turn and holds an
  assistant turn. A row whose only message has role `document` is plain text, trained throughout (C18's
  long-context replay). `--data` takes files, directories and globs; epoch 1 keeps their order, and each later epoch
  is shuffled.
- **Output:** files of 16 rows of 65,536 tokens, each row whole documents. A longer document keeps its first 65,536
  tokens; `MANIFEST.json` counts them, and the conversations left with no trained token (an assistant span
  MaxText's check rejects, or answers cut off). `render/` is scratch.
- **Long documents and bad rows:** `--over-length drop` leaves a document longer than a row out whole instead of
  cutting it. `--bad-rows skip` leaves out a row that cannot be rendered (an opening assistant turn, a system
  message after the first turn, no assistant turn, tool-call arguments that are not a JSON object) instead of
  stopping. `MANIFEST.json` counts both, per input file.
- **131,072-token rows:** `--sequence-length 131072` packs rows twice as long, and `train.sh` reads the length from
  `MANIFEST.json`: it sets `max_target_length`, defaults to 48 rows a step (C18's tokens per step) and needs one of
  the meshes named at its top. Nothing has trained at this length yet; the ledger's H294 holds the compile checks
  and the gates a production run must pass.
- **Large inputs:** each input file renders in one process. `--split-rows 2000` renders a file in pieces of about
  2,000 rows (whole parquet row groups) across the workers, and writes the same stream.
- **Checked against C18:** `--data text/ --data medical/ --data 'agentic/pool-*.parquet' --epochs 2` over C18's
  upload gives C18's stream byte for byte. With `--workers 64`, tokenizing took 5.2 hours and each epoch's 33,139
  files 10 minutes; `render/` held 171 GB and each epoch's files 35 GB.

### Known gaps

- **Starting from an SFT checkpoint.** The config resets the `<think>` and `</think>` embedding rows whenever a run
  starts at step 0, which is right for a base and wrong for a trained model. Continuing from a trained save, pass
  `--extra "olmo_seed_token_rows=[]"`.
- **Export to Hugging Face** for these checkpoints is not in this repository yet.

## Ai2's cluster, in brief

- Use the `post-training` Kueue queue only. A job inside its own queue's quota is never preempted
  ([cluster](tpu_sft/cluster.md)).
- Stop a run by deactivating its Kueue workload, not by suspending the JobSet:
  `kubectl -n olmo patch $(kubectl -n olmo get workloads -o name | grep "/jobset-<name>-") --type merge -p '{"spec":{"active":false}}'`.
- Data, tokenizers and checkpoints live in `gs://ai2-olmo-dev/post-training/`, in `us-central2`. Mount only `data/`
  and `tokenizers/`, never a folder that holds checkpoints. Delete nothing there that isn't yours.
- Compare a TPU arm only with a TPU control on the same slice shape and recipe, never with a GPU run.
