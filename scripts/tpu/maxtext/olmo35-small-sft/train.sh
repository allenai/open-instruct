#!/bin/bash
# Olmo 3.5 Small text SFT on TPU in one command: C18's trainer and recipe on a prepacked text stream.
#
# Run it on every host of a TPU slice (xpk --command, a JobSet, gcloud ... ssh --worker=all) inside the image below.
# It trains MaxText's pre_train trainer with configs/olmo/olmo35_small_mm_sft_64k.yml, the config of the Olmo 3.5 Small
# release SFT (the ledger's H269, arm C18), text only: the C18 run with its image rows left out. What is fixed here is
# the recipe; what you choose is where it runs (--chips, --mesh) and what it trains on (--stream, --epochs, --base).
#
#   bash train.sh --stream gs://.../c18 --epochs 2 --base gs://.../checkpoints/14105/items \
#     --output gs://.../runs --name c18-text-s0 --chips 3072 \
#     --mesh "ici_data_parallelism=24 ici_fsdp_parallelism=4 ici_expert_parallelism=32"
#
# --stream  a prepacked stream: <stream>/MANIFEST.json ("files", "rows", "epochs": {"E1": files, ...}) and
#           <stream>/steps/step00001.npz ... (input_ids and label_mask [rows, 65536], doc_lens), read row by row in
#           file order. gs:// or a local path. prepare.py, beside this script, makes one from chat parquet. Rows are
#           65,536 tokens, or 131,072 when MANIFEST.json says "sequence_length": 131072 (prepare.py
#           --sequence-length 131072); see "131,072-token rows" below.
# --epochs  how much of the stream to train, in epochs of it (default: all of it). Steps = floor(epochs x rows per
#           epoch / --rows); the LR schedule spans exactly those steps (3% warmup, one step at peak, then linear to 0).
# --rows    sequences per step (default 96 of 65,536 tokens, C18's; 48 of 131,072, the same tokens per step). --lr
#           defaults to 1.8e-4 x sqrt(rows / 96), with rows counted in 65,536-token units: 1.8e-4 at 96 rows (C18)
#           and 7.3e-5 at 16 rows (the 512-chip runs); other values are that rule, not a measured optimum.
# --chips   chips in the slice; per_device_batch_size = rows / chips.
# --mesh    MaxText ici_* axes. On v4 (32 GiB of HBM) a 64K row needs 32 chips (expert 32) with this config's
#           zero-drop MoE buffer (ragged_buffer_factor 14); the C18 mesh on 3,072 chips is data 24 x fsdp 4 x expert 32,
#           and 512 chips run data 4 x fsdp 4 x expert 32 at 16 rows. Chips with more HBM can split rows fewer ways.
# --extra   further MaxText overrides, last on the command line (e.g. ragged_buffer_factor=..., remat_policy=...).
# --checkpoint-period  steps between checkpoints (default 500).
# --dry-run print the settings and the command, then exit without touching TPUs.
#
# 131,072-token rows: the stream's length sets max_target_length (with the image limits the ledger's H294 compiled
# beside it, unused in a text run). H294's compile checks on the 3,072-chip v4 slice (Beaker
# 01M8Z90MZ4NDNPKG9K0CRZ45WV, compile only, with the image mixture) passed for two layouts:
#   48 rows, the same tokens per step as C18, which needs context parallelism to cover the chips:
#     --mesh "custom_mesh_and_rule=cp-as-ep ici_data_parallelism=12 ici_fsdp_parallelism=1 ici_context_parallelism=64 ici_expert_parallelism=4"
#     --extra "kda_pallas_fused=false"    (the fused KDA kernel rejects a row split 64 ways)
#   96 rows, twice C18's tokens per step, on C18's own mesh and kernel:
#     --rows 96 --mesh "ici_data_parallelism=24 ici_fsdp_parallelism=4 ici_expert_parallelism=32"
# A mesh with ici_context_parallelism above 1 runs with context_parallel_load_balance=False, the config's value:
# with it on, the SFT input path gave wrong losses (the ledger's AGENTS.md), so setting it true is refused.
# Nothing has trained at this length yet. H294's gates (step-1 loss against an HF forward, steps 1-6 against a second
# mesh, the routing-drop budget) are the checks to pass before a production run.
#
# Rerunning the same command with the same --output and --name resumes from the latest checkpoint; the loader starts at
# the restored step. Rerunning a finished run fails at once: MaxText refuses a checkpoint already at the last step.
# Every host copies /tmp/tpu_logs/tpu_driver.ERROR and the tail of its log to <output>/<name>/host-logs/ on exit
# (a gs:// --output only).
# Environment: LIBTPU_INIT_ARGS and TPU_MEGACORE default to C18's v4 values (--no-v4-flags leaves both unset);
# WANDB_API_KEY, if set, turns on Weights & Biases (WANDB_PROJECT, default olmo35-maxtext). The image has no wandb,
# so the launcher pip-installs it (WANDB_VERSION, default 0.30.0).
#
# Image (MaxText abhishekraok/maxtext@263bc64b at /deps, as C18 ran):
#   us-docker.pkg.dev/ai2-olmo/olmo/maxtext@sha256:263edba9209b1e4002f485cb35d439ca4c12933c23a9f225a44125d6620b9469
set -euo pipefail

usage() {
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit "${1:-2}"
}

STREAM="" EPOCHS="" BASE="" OUTPUT="" NAME="" ROWS="" CHIPS="" MESH="" LR="" EXTRA="" CHECKPOINT_PERIOD=500
DRY_RUN="${DRY_RUN:-}" V4_FLAGS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stream) STREAM="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --rows) ROWS="$2"; shift 2 ;;
    --chips) CHIPS="$2"; shift 2 ;;
    --mesh) MESH="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --extra) EXTRA="$2"; shift 2 ;;
    --checkpoint-period) CHECKPOINT_PERIOD="$2"; shift 2 ;;
    --no-v4-flags) V4_FLAGS=""; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done
for v in STREAM BASE OUTPUT NAME CHIPS MESH; do
  if [[ -z "${!v}" ]]; then
    echo "--$(tr '[:upper:]' '[:lower:]' <<<"$v") is required" >&2
    usage
  fi
done
if [[ ! "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "--name must start with a letter or digit and hold only letters, digits, '.', '_' and '-'" >&2
  exit 2
fi
if [[ "$MESH" == *per_device_batch_size* ]]; then
  echo "--mesh sets the ici_* axes only; per_device_batch_size comes from --rows / --chips" >&2
  exit 2
fi
STREAM="${STREAM%/}"
OUTPUT="${OUTPUT%/}"
# The trainer runs from /deps, so local paths become absolute against the caller's directory; gs:// stays as given.
for v in STREAM BASE OUTPUT; do
  if [[ "${!v}" != gs://* && "${!v}" != /* ]]; then
    printf -v "$v" '%s/%s' "$PWD" "${!v}"
  fi
done

# The schedule, from the stream's MANIFEST.json: steps, LR, warmup and decay fractions, the skip-guard cap.
read -r STEPS PDBS LR WARMUP DECAY MAX_SKIPS TEXT_ROWS STREAM_EPOCHS ROWS SEQ < <(
  python3 - "$STREAM/MANIFEST.json" "$EPOCHS" "$ROWS" "$CHIPS" "$LR" <<'PY'
import json, math, sys
from fractions import Fraction

path, epochs, rows, chips, lr = sys.argv[1:]
if path.startswith("gs://"):
  from google.cloud import storage
  bucket, _, name = path[len("gs://"):].partition("/")
  manifest = json.loads(storage.Client().bucket(bucket).blob(name).download_as_bytes())
else:
  manifest = json.loads(open(path).read())
files, total = int(manifest["files"]), int(manifest["rows"])
seq = int(manifest.get("sequence_length", 65536))
if seq not in (65536, 131072):  # the lengths with known settings for olmo35_small_mm_sft_64k.yml
  sys.exit(f"MANIFEST.json: rows of {seq} tokens; train.sh trains rows of 65,536 or 131,072")
if files <= 0 or total <= 0:
  sys.exit(f"MANIFEST.json: files and rows must be positive, got files={files} rows={total}")
per_epoch = sorted(set(int(v) for v in manifest["epochs"].values()))
n_epochs = len(manifest["epochs"])
if total % files or len(per_epoch) != 1 or per_epoch[0] * n_epochs != files:
  sys.exit(f"MANIFEST.json: expected equal epochs of whole files, got files={files} rows={total} epochs={manifest['epochs']}")
rows_per_epoch = per_epoch[0] * (total // files)
rows, chips = int(rows) if rows else 96 * 65536 // seq, int(chips)
epochs = Fraction(epochs) if epochs else Fraction(n_epochs)
if rows <= 0 or chips <= 0 or not 0 < epochs <= n_epochs:
  sys.exit(f"need rows > 0, chips > 0 and 0 < epochs <= {n_epochs} (the stream's epochs); got {rows}, {chips}, {epochs}")
pdbs = Fraction(rows, chips)
if int(chips * float(pdbs)) != rows:  # MaxText's own arithmetic for the global batch
  sys.exit(f"--rows {rows} / --chips {chips} = {float(pdbs)!r} per device, which MaxText turns into {int(chips * float(pdbs))} rows")
steps = int(epochs * rows_per_epoch // rows)
if steps < 1:
  sys.exit(f"{epochs} epochs of {rows_per_epoch} rows is less than one step of {rows} rows")
measured_lr = dict([(96, 1.8e-4), (16, 7.3e-5)])  # no brace literals: bash 3.2 brace-expands them in this heredoc
units = Fraction(rows * seq, 65536)  # rows in 65,536-token units: the LR rule follows tokens per step
lr = float(lr) if lr else measured_lr.get(units, 1.8e-4 * math.sqrt(units / 96))
warmup = int(steps * 0.03)
# int(steps * f) == warmup despite float rounding; decay covers the rest but one step at peak, as C18's schedule did.
warmup_frac = (warmup + 0.5) / steps
print(steps, float(pdbs), repr(lr), repr(warmup_frac), repr(1 - warmup_frac), max(1, round(steps / 100)),
      steps * rows, n_epochs, rows, seq)
PY
)

export OLMO_MM_TEXT_NPZ_DIR="$STREAM/steps"
export OLMO_MM_IMAGE_ROWS=0
export OLMO_MM_SCHEDULE_STEPS="$STEPS"
export OLMO_MM_TEXT_ROWS="$TEXT_ROWS" # the loader refuses to start if steps x rows differs
export OLMOE3_ENABLE_2STAGE_RS="${OLMOE3_ENABLE_2STAGE_RS:-0}"
export OLMOE3_FAST_HOST_LOOP="${OLMOE3_FAST_HOST_LOOP:-1}"
export OLMOE3_FAST_SC_DEVICE_PUT="${OLMOE3_FAST_SC_DEVICE_PUT:-1}"
export ENABLE_PJRT_COMPATIBILITY="${ENABLE_PJRT_COMPATIBILITY:-true}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-tpu,cpu}"
if [[ -n "$V4_FLAGS" ]]; then
  export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_spmd_rng_bit_generator_unsafe=true --xla_tpu_bf16_emission_mode=NATIVE_EMISSION --xla_tpu_scoped_vmem_limit_kib=16384 --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_enable_async_collective_permute=true --xla_jf_rematerialization_percent_shared_memory_limit=98 --xla_tpu_user_reserved_hbm_bytes=0}"
  export TPU_MEGACORE="${TPU_MEGACORE:-MEGACORE_DENSE}"
fi
# It corrupted an MoE router gradient on a v4 8x8x8 (docs/algorithms/tpu_sft/traps.md, "Changing the recipe").
if [[ "${LIBTPU_INIT_ARGS:-}" == *xla_tpu_enable_async_ragged_all_to_all* ]]; then
  echo "ERROR: LIBTPU_INIT_ARGS must not set --xla_tpu_enable_async_ragged_all_to_all" >&2
  exit 1
fi

CONFIG=/deps/src/maxtext/configs/olmo/olmo35_small_mm_sft_64k.yml
# Overrides the row length and the mesh need, placed before --extra.
LENGTH=""
if [[ "$SEQ" == 131072 ]]; then
  LENGTH="max_target_length=131072 olmo_max_crops_per_seq=1024 olmo_max_pooled_patches_per_seq=131072"
fi
if [[ "$MESH $EXTRA" =~ context_parallel_load_balance=[Tt]rue ]]; then
  echo "ERROR: context_parallel_load_balance must stay False for SFT (see the 131,072-token rows note in $0)" >&2
  exit 1
fi
if [[ "$MESH" =~ ici_context_parallelism=([0-9]+) ]] && (( BASH_REMATCH[1] > 1 )); then
  LENGTH="${LENGTH:+$LENGTH }context_parallel_load_balance=False"
fi
HOST="${JOB_COMPLETION_INDEX:-${TPU_WORKER_ID:-$(hostname)}}"
LOG=/tmp/train.log
cat <<INFO
=== Olmo 3.5 Small text SFT (C18 recipe), host $HOST ===
  run        : $OUTPUT/$NAME (checkpoint every $CHECKPOINT_PERIOD steps)
  base       : $BASE
  stream     : $STREAM ($EPOCHS${EPOCHS:+ of }$STREAM_EPOCHS epochs)
  schedule   : $STEPS steps x $ROWS rows x $SEQ tokens; LR $LR, warmup fraction $WARMUP, linear to 0
  slice      : $CHIPS chips, per_device_batch_size $PDBS, $MESH
  length/mesh: ${LENGTH:-<none>}
  extra      : ${EXTRA:-<none>}
  libtpu     : ${LIBTPU_INIT_ARGS:-<unset>}; TPU_MEGACORE ${TPU_MEGACORE:-<unset>}
INFO

wandb_args=()
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  export WANDB_RUN_ID="${WANDB_RUN_ID:-$NAME}"
  wandb_args=(enable_wandb=true wandb_project_name="${WANDB_PROJECT:-olmo35-maxtext}" wandb_run_name="$NAME")
fi

set -f # overrides may hold [..] lists; no globbing
# shellcheck disable=SC2206 # MESH, LENGTH and EXTRA are meant to split.
cmd=(python3 -m maxtext.trainers.pre_train.train "$CONFIG"
  run_name="$NAME" base_output_directory="$OUTPUT" load_parameters_path="$BASE"
  steps="$STEPS" learning_rate_schedule_steps="$STEPS" learning_rate="$LR"
  lr_schedule_type=wsd wsd_decay_style=linear learning_rate_final_fraction=0.0
  warmup_steps_fraction="$WARMUP" wsd_decay_steps_fraction="$DECAY"
  per_device_batch_size="$PDBS" $MESH
  checkpoint_period="$CHECKPOINT_PERIOD" checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false
  remat_policy=full skip_guard=true skip_guard_cap_counts_spikes=false skip_guard_max_skips="$MAX_SKIPS"
  abort_on_nan_loss=false abort_on_inf_loss=false olmo_mm_text_replay_eos_mask=true
  log_period=1 enable_single_replica_ckpt_restoring=false jax_cache_dir="$OUTPUT/jax_cache"
  ${wandb_args[@]+"${wandb_args[@]}"}
  $LENGTH $EXTRA)
if [[ -n "$DRY_RUN" ]]; then
  echo "DRY_RUN: OLMO_MM_TEXT_NPZ_DIR=$OLMO_MM_TEXT_NPZ_DIR OLMO_MM_TEXT_ROWS=$OLMO_MM_TEXT_ROWS (cd /deps && ${cmd[*]})"
  exit 0
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: $CONFIG is not in this image; use the image named at the top of $0" >&2
  exit 1
fi
upload_logs() {
  local rc=$?
  set +e
  if [[ "$OUTPUT" == gs://* ]]; then
    python3 - "$OUTPUT/$NAME/host-logs" "$HOST" "$LOG" <<'PY' || true
import os, sys
from google.cloud import storage
dest, host, log = sys.argv[1:]
bucket_name, _, prefix = dest[len("gs://"):].partition("/")
bucket = storage.Client().bucket(bucket_name)
for src, name in (("/tmp/tpu_logs/tpu_driver.ERROR", "tpu_driver.ERROR"), (log, "train.log.tail")):
  if os.path.isfile(src):
    data = open(src, "rb").read()
    bucket.blob(f"{prefix}/host-{host}-{name}").upload_from_string(data[-2_000_000:] if name.endswith(".tail") else data)
PY
  fi
  exit "$rc"
}
trap upload_logs EXIT

if [[ ${#wandb_args[@]} -gt 0 ]] && ! python3 -c 'import wandb' 2>/dev/null; then
  # The image has no wandb; pin it so pip changes none of the image's own packages. Needs PyPI from every host.
  python3 -m pip list --format=freeze >/tmp/image-packages.txt
  python3 -m pip install --quiet --root-user-action=ignore -c /tmp/image-packages.txt "wandb==${WANDB_VERSION:-0.30.0}"
fi

# Hosts that build the loader before the checkpoint load reach Orbax's barrier minutes late; its default is 300 s.
orbax_multihost=$(python3 -c 'import orbax.checkpoint.experimental.v1._src.synchronization.multihost as m; print(m.__file__)')
sed -i "s/^_DEFAULT_BARRIER_TIMEOUT = .*/_DEFAULT_BARRIER_TIMEOUT = ${OLMO_ORBAX_BARRIER_TIMEOUT:-3600}/" "$orbax_multihost"
ulimit -c 0 # an aborting host would write ~75 GB of core to the container's disk
export PYTHONUNBUFFERED=1
cd /deps
set +e
"${cmd[@]}" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e
if [[ $rc -ne 0 ]]; then
  echo "train exited with $rc" >&2
  exit "$rc"
fi
# The trainer exits 0 when the stream stops early (an unreadable step file becomes StopTraining), so require the
# final step. Its log counts steps from 0: the last of $STEPS is $((STEPS - 1)).
last=$(grep -oE 'completed step: [0-9]+' "$LOG" | tail -1 | grep -oE '[0-9]+$' || true)
if [[ "$last" != "$((STEPS - 1))" ]]; then
  echo "STEP-GUARD: train exited 0 but its last completed step is ${last:-none}, not $((STEPS - 1))" >&2
  exit 3
fi
echo "STEP-GUARD: completed all $STEPS steps"
