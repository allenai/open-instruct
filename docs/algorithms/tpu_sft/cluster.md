# TPU cluster: access, layout and cost

Ai2's `gke-tpu-v4` cluster, for anyone launching post-training there. The entry point is the [TPU SFT guide](../tpu_sft_guide.md).

## Before you start

- **IAM on the `ai2-olmo` GCP project**, e.g. `roles/container.developer`.
- **A network the cluster accepts.** [allenai/olmo-gcp-infra's README](https://github.com/allenai/olmo-gcp-infra#connecting-to-gke-tpu-v4)
  lists them: the office IPs, its Tailscale exit nodes, and Beaker sessions on `ai2/hammond`. From anywhere else, use the
  DNS endpoint (`--dns-endpoint`). Then:

  ```bash
  gcloud container clusters get-credentials gke-tpu-v4 --zone us-central2-b --project ai2-olmo
  kubectl -n olmo get workloads
  ```

  `kubectl` needs `gke-gcloud-auth-plugin` (`gcloud components install gke-gcloud-auth-plugin`, or a binary in `~/.local/bin`).
- **gcloud logins expire about daily, and kubectl then fails quietly.** Watchers go blind without an error. Agents
  use the service account `tpu-posttrain-agent@ai2-olmo.iam.gserviceaccount.com`: export
  `CLOUDSDK_CORE_ACCOUNT` to it in every process, background watchers included. Move
  `~/.kube/gke_gcloud_auth_plugin_cache` aside when switching identity, or kubectl keeps the cached one. People log in
  with their own account.
- **Label each JobSet with the person it is for.** Set `allenai.org/launched-by` in `metadata.labels` to their
  email before `@allenai.org` (`chrisg`). Agents must set it: the cluster's audit log records only the shared service
  account for their launches, so the label is the only record of whose run it is. People launching with their own
  login are already named in the audit log and may leave it unset or at `CHANGE_ME`. The overlays in
  `scripts/tpu/maxtext/k8s/` ship it as `CHANGE_ME`: agents edit it in `jobset.yaml` before applying, since the next
  `kubectl apply -k` reverts a label added by hand. For a JobSet made another way, such as with `xpk`, add it
  afterwards: `kubectl -n olmo label jobset <name> allenai.org/launched-by=<alias>`. A missing label never stops a job; the
  cluster only warns at creation.
- **Agents.** Claude Code and Codex in this repo load a summary of this guide's rules from the
  [`tpu` skill](https://github.com/allenai/open-instruct/blob/main/.claude/skills/tpu/SKILL.md). Update it when you change
  a rule here.
- **Where things live.** Everything is in `us-central2`. Data, tokenizers and checkpoints are in `gs://ai2-olmo-dev/post-training/`,
  and the nodes mount its `data/` and `tokenizers/` subfolders, each on its own, under `/mnt/post-training` through
  gcsfuse. Never mount a folder that holds checkpoints: the metadata prefetch lists all of it on every host at every
  pod start (`k8s/narrow_mounts.py` narrows an overlay). Images are in
  `us-docker.pkg.dev/ai2-olmo/olmo/maxtext-posttrain`.

## What the cluster is

`gke-tpu-v4` holds 4,096 reserved v4 chips at 4 per host. Since 2026-11-03 they are cut into three `4x4x8` slices
(128 chips), one `8x8x8` (512) and hero's `8x8x48` (3,072), with 128 chips held back so GKE can auto-repair failed
nodes. The layout changes as the cluster's admins reslice it, so check it before planning:
`kubectl get nodes -L cloud.google.com/gke-tpu-topology --no-headers | awk '{print $NF}' | sort | uniq -c` (hosts per
topology, 32 per `4x4x8`; the 2026-11-03 layout prints 96 `4x4x8`, 128 `8x8x8` and 768 `8x8x48`). A slice runs one job at a time. Kueue admits jobs from four queues in one cohort:

| Queue | Who | Nominal quota (chips) |
|---|---|---|
| `hero` | the main pretraining run | `8x8x48`: 3,072 |
| `dev` | tests | one `4x4x8`: 128 |
| `post-training` | us | the `8x8x8`: 512; two `4x4x8`s: 256 |
| `data-adaptation` | | none |

Every queue has `reclaimWithinCohort: Any`, `borrowWithinCohort: Never` and `withinClusterQueue: Never`, so a job
running within its own queue's nominal quota is never preempted, and a queue can reclaim only quota that another has
borrowed from it. Dev may borrow an idle post-training `4x4x8`, which we reclaim when we need it; a post-training job
on quota borrowed from hero or dev is preempted when they want it back. Read from
`kubectl get clusterqueues -o json` (`spec.resourceGroups[].flavors[].resources[].nominalQuota`) on 2026-11-05 at
11:30 PST; re-read it before planning, since the admins change it.

**Use `post-training`.** Checkpoint often enough to lose little on a preemption, and never hold a slice in a way that
delays hero.

The Tiny recipe needs exactly a `4x4x8`: its mesh puts one 64K row on 8 chips, so 128 chips hold its 16 rows. The
`8x8x8` ran the same mesh at 64 rows per step, which is a different recipe (H078's 4x batch). Its measured 16-row
configuration used `olmo35-cp-ep`, splitting each row 32 ways and changing the MoE load-balance term. Measured meshes are
in [Changing the recipe](traps.md#changing-the-recipe).

## Cost per slice

From TensorBoard `perf/*`. Throughput is tokens per chip-second: tokens per device per step divided by the mean
step time over steps 31-100, so a stalled step counts at its full cost.

| slice | config | rows/step | median s/step | tokens/s/chip | steps over 3x median |
|---|---|---|---|---|---|
| `4x4x8` | the Tiny recipe (A0') | 16 | 3.88 | 2,055 | 0 |
| `8x8x8` | H078's config, with the data-order shim (H088 opt-a) | 64 | 4.28 | 1,386 | 4.3% (13% over H078's whole runs) |
| `8x8x8` | same, no shim and no batch hashes (H088 opt-b) | 64 | 4.23 | 1,887 | 0 |
| `8x8x8` | opt-b + `remat_policy=save_dot_except_mlp` (H088 opt-c) | 64 | 4.18 | 1,900 | 0; a tie, keep `full` |

Measurement windows: the `4x4x8` row is from 2026-10-14 and the `8x8x8` rows from 2026-10-18 (H088, the pre-split
slice), each taking tokens/s/chip from the mean step over steps 31-100. The 2026-11-05 sweep figures quoted below
(4.24 s, 1,934 tokens/s/chip for opt-b's config) take the median of steps 3-14 on the recreated slice, so they don't
mix with this table.

Startup before step 1 (pods, restore, an 11-12 min compile) adds 20-35 min on either slice, paid again at every
resume.

- **Use a `4x4x8` for the Tiny recipe.** Among the measured configurations it used the fewest chip-hours per token.
  The `8x8x8` rows above date from before its 2026-10-21 split. On the slice recreated on 2026-11-03, opt-b's config
  measured 4.24 s and 1,934 tokens/s/chip (median of steps 3-14, 2026-11-05; see [Changing the recipe](traps.md#changing-the-recipe)). The `8x8x8` overlay is `k8s/olmo35-sft-8x8x8/`: the same token budget at 64 rows and 2,942 steps. Its data order
  differs from the `4x4x8` recipe's, so an arm on it needed a control on the same slice and config. Without the shim
  the `8x8x8` is projected at ~1.09x the chip-hours of the `4x4x8`, finishing a run ~3.6x sooner (H088, allenai/open-instruct#2020). This is a steady-state projection,
  not a measured cost. Both rates come from stall-free 70-step windows on different days (`4x4x8` 10-14, `8x8x8`
  10-18). The `8x8x8`'s stall rate over a whole run without the shim is not measured. The `8x8x8` could not run the 16-row recipe at that rate (see
  [Changing the recipe](traps.md#changing-the-recipe)).
- **`8x8x8` input stalls (H088).** H088 removed the data-order shim (`MAXTEXT_R2_DATA_EMULATION`) and
  `MAXTEXT_LOG_BATCH_HASH=1` together, so their separate contributions are not isolated. With both, one step in eight stalled for 20-35 s, at the same steps in
  every run, and H078's runs cost 1.8-1.9x the chip-hours of a `4x4x8`. In xprof the stall is one host's input
  pipeline (grain `process_prefetch` waiting 29 s) while every TPU waits for its batch in `jit__device_put_reshard`.
  The HF input pipeline allows at most one grain worker, so more workers are not a fix.
- **Regular 20-60 s steps on the streaming loader are its read-ahead.** Each data host tokenizes in blocks of 1,000
  documents on one reader thread, behind a 128-row buffer (`prefetch_buffer_size` in MaxText's
  `hf_data_processing.py`), so the step waits about once per 1,000 documents per host. Small on the `8x8x8` averaged
  7.4 s a step against 4.7 s steady; a 2,048-row buffer (`MAXTEXT_HF_PREFETCH_ROWS=2048`, abhishekraok/maxtext
  from ef157c29) removed the waits without changing a batch (ledger H267, Amendment 5). Prepacked step files avoid them too.
- **Keep `remat_policy=full`.** Saving dot outputs except the MLP's gained 0.7%, with the same loss.
- Outside stalls a step is ~4.0 s of device compute and ~0.2-0.5 s idle. FSDP all-gather waits are ~16% of the
  compute, and `num_vocab_tiling=16` costs ~4% (the 205 MB embedding is all-gathered and its gradient all-reduced
  96 times a step).
- Both slices run at ~4% of v4's 275 TFLOP/s bf16 peak by MaxText's own FLOP count.
- `jax` `memory_stats()` peaks (0.9-2.3 GiB) leave out XLA temporaries: the same `8x8x8` config needed 32.17 GB at
  compile with `ragged_buffer_factor=4.0`. Read HBM headroom from the compile error or xprof, not from those lines.
