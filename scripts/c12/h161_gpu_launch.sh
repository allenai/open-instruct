#!/bin/bash
# Ledger H161 GPU companion (registration DRAFT, awaiting the owner): C12 SFT of B2 on holmes with OLMo-core, H149's
# c12-b2 recipe as far as the GPU path can express it. Writes a raw Beaker spec (2 replicas x 8 GPUs, H111's c11 spec
# with the C12 values) and submits it; DRY_RUN=1 prints the spec instead.
#
#   scripts/c12/h161_gpu_launch.sh <hero|ctrl> <34521|34522> <smoke|resume|train>
#
#   hero   two full passes over the C12 cache: 2 x floor(I_C12 / 16) = 2 x 28,092 = 56,184 steps, --num_epochs 2.
#          OLMo-core's loader drops each epoch's partial last batch (449,487 = 16 x 28,092 + 15), so step 56,185
#          would open a third epoch; the trainer reshuffles epoch 2 with seed + epoch.
#   ctrl   H149's c12-b2 length S = 16,303 steps (phi = 0.5803 of one pass), --num_epochs 1.
#   b1r    ledger H182 (b1-c12r-gpu): base B1 (step20000), peak LR 2e-4, plus the 10% LC replay dir as
#          --extra_numpy_dirs; S_R=<steps> is required (H182 R4', per seed, from the offline loader replay).
#   sct    ledger H196 (s-c): b1r on B2 tmax (step22320), two passes over the union (--num_epochs 2), seed 34521;
#   scn    the same on B2 noag (step21159). S_R=<steps> from H196 R4'; permanent checkpoint at the end of epoch 1.
#   scb    the same on B1 (step20000, b1r's base and HF reference): S-C on B1, the owner's 2026-11-06 order.
#   c14f   ledger H202 (c14f-b1): b1r with the fixed C14 add-on cache as a second extra dir, before the replay
#          (C14F_ADDONS, the cache c14f_tok.sh wrote, then H202's 10% replay dir); S_R=<steps> from H202 R4'.
#   rfn    ledger H210 (c12rf): scn with the release data fixes. The C12rf cache (C12's frozen parquets minus the release
#          manifest's rows, plus 116 identity rows at 1.0, tokenizer revision 03c29652; RF_CACHE names it) in place of
#          C12's, H182's replay dir, two passes, seed 34521, noag. S_R=<steps> from H210 R4'. Placement excludes
#          holmes-cs-aus-544 (EXCLUDE_HOSTS, a hostname list of the live holmes nodes minus those).
#   c16vs4 ledger H275's treatment arm (c16-vs4): c16n with the Dolci parquet replaced by the voice-and-safety swapped
#          one (VS4_DOLCI_PARQUET) and the new-sources parquet added as a sixth mixer source at 1.0 (VS4_NEW_PARQUET).
#          Everything else is c16n's. Workspace ai2/oe-olmo3p5-eval (WORKSPACE), priority urgent, min-runtime 8h,
#          timeout 48h, W&B off and its secret not mounted (chrisg_WANDB_API_KEY is not in that workspace). The cache name
#          is new: MODE=tokenize prints it (H161-NUMPY-CACHE) and train/smoke require it as VS4_CACHE, which becomes
#          EXPECTED_NUMPY_CACHE and is also checked on disk before any GPU starts. Optional VS4_DOLCI_SHA256 and
#          VS4_NEW_SHA256 are checked in the tokenize job. Tokenize runs in ai2/olmo-instruct by default (WORKSPACE_TOK):
#          the eval workspace has no allocation on the CPU clusters.
#   tokenize   (mode) 1 node, 0 GPUs: olmo_core_finetune.py --cache_dataset_only with the arm's exact tokenization
#          arguments (patched for speed, below); prints the numpy cache dir name to pass back as VS4_CACHE.
#   seed   --data_loader_seed; --seed stays 33333 because it names the cache (bf82a8fab8-6068a350-rowaligned).
#   smoke  30 steps at the real size (2 x 8 GPUs), through scripts/c12/h161_smoke_wrap.py: every rank dumps its
#          step-1 batch, no final checkpoint; then replica 0 runs scripts/c12/h161_refce.py on GPU 0, the HF step-1
#          CE of that batch through H149's seeded B2 export (gate (1)). Timeout 1 h.
#   resume the auto-resume gate (G3): the smoke's 30-step schedule with autoResume, every rank logging a hash of every
#          batch (H161-BH), an ephemeral checkpoint at step 10, and a hold after step 19 (H161-HOLD) during which the
#          operator runs `beaker job preempt <either job>`. Beaker requeues both replicas; the same command finds
#          step10 in OUTPUT_DIR and continues at step 11, replaying steps 11-19. No step-1 dump, no HF reference.
#          MAX_RETRIES defaults to 1 here, so a hold that expires unpreempted (exit 3) still exercises the resume
#          path, through Beaker's retry instead of its preemption requeue. Timeout 2 h.
#   train  the run. Permanent checkpoint at the end of epoch 1 (hero) or half way (ctrl), plus the final one;
#          ephemeral every SAVE_EVERY steps (default 1000: ~30 min at H111's 1.80 s/step; set from the smoke's mean).
#
# Resuming: olmo_core_finetune.py calls trainer.maybe_load_checkpoint(OUTPUT_DIR) before anything else, so the same
# command run again continues from the latest complete stepNNNN in OUTPUT_DIR (weights, optimizer, step counter, LR
# position, data-loader epoch/batches_processed/seed, RNG); the base weights are loaded only when OUTPUT_DIR holds no
# checkpoint. OUTPUT_DIR has no timestamp, so a requeued or retried job lands in the same place.
#
# Env: IMAGE (default the H111 image, built from open-instruct@37a119ffd, whose open_instruct/ is identical to
# 97ac1b53a, the commit that built the C12 cache), PRIORITY (high), MIN_RUNTIME, TIMEOUT, SAVE_EVERY,
# AUTO_RESUME (default 1 for resume and train, 0 for smoke: Beaker requeues the task after a preemption),
# MAX_RETRIES (default 0, 1 for resume: Beaker reruns a task that failed, which then resumes the same way),
# RESUME_FROM=<other dir>/stepNNNN to start from a checkpoint outside OUTPUT_DIR (ignored once OUTPUT_DIR holds one),
# WAIT_FOR_BASE=<minutes> (default 0: the job waits that long for the base's RECEIPT.json, then
# exits 3 without training; for a smoke queued while the conversion job is still running), DRY_RUN=1.
#
# Tokenize-mode patches. The image's open-instruct (37a119ffd) is patched in the container before tokenizing, in this
# order; each step fails the job with H161-*PATCH-FAILED if it does not apply. (1) sed: a resume with every row already
# collected uses select([]) instead of select(range(N, N)), which datasets rejects. (2) tok_stats_patch.py: chunked
# trainable-token sums. (3) tok_count_patch.py: backport of #1904, Arrow-batch token counting. (4) tok_collect_patch.py:
# threaded Arrow collect loop. (5) tok_row_cache_patch.py: a row-level tokenization cache on WEKA, on by default
# (TOK_ROW_CACHE=<dir> moves the store, default /weka/olmo-3p5-post-checkpoints/chrisg/token-row-cache; =off disables).
# All five keep the output byte-identical (test_tok_collect_patch.py, test_tok_row_cache.py), which matters because the
# cache directory name hashes the arguments, not the code. Copied from chrisg/qwen-c12-b1r (5790fd50a).
# Notes: dev/projects/2026-11-12--sft-tokenization-speedups/README.md.
#
# Before the first launch, the cache must resolve inside a Beaker job: setup_tokenizer_and_cache forces
# --local_cache_dir to the oe-adapt deletable cache when BEAKER_JOB_ID is set, so that dir holds a symlink
# numpy_sft/bf82a8fab8-6068a350-rowaligned -> the frozen C12 cache (made 2026-10-30). EXPECTED_NUMPY_CACHE makes any
# other resolution die before tokenizing or touching a GPU.
set -euo pipefail
ARM="${1:?hero or ctrl}"
SEED="${2:?data loader seed 34521 or 34522}"
MODE="${3:?smoke or train}"
case "$SEED" in 34521|34522) ;; *) echo "seed must be 34521 or 34522" >&2; exit 1 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"

IMAGE="${IMAGE:-01M5KX4ZAN00BJ00ARS7FNG79T}"
WORKSPACE="${WORKSPACE:-}"
# B2's LM tensors as fp32 optimizer masters (scripts/c12/b2_lm_to_olmocore_dcp.py; RECEIPT.json one level up).
MODEL=/weka/olmo-3p5-post-checkpoints/bases/olmo35-small-mm-ckpt2-256k-amt/step22240-lm-olmocore/model_and_optim
# H149's seeded B2 HF export (G4), the step-1 CE reference.
HF_REF=/weka/olmo-3p5-post-checkpoints/abhishekr/tpu-posttrain/hf/olmo35-small-mm-ckpt2-256k-amt-step22240-base-h149-c12seed
# C12 as frozen (ledger experiments/c12/a7/freeze/freeze_receipt.json): paths and weights exactly as the cache build.
P=/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c12/data/parquets-a3
MIXER="$P/dolci-think-clean-v1-en-dbv-5bd68837-c12a3-9707a865.parquet 1.0 \
$P/nemotron-tool-oi-en-bd-825bdb83-c12a3-be9ec34a.parquet 0.862426 \
$P/nemotron-sci-v2-h083sel-bd-16f9aaaa-c12a3-25035bd6.parquet 3.03277 \
/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c12/if/nemotron-ifchat-v3-if-decontam-1fee8794-c12-4e2daf40.parquet 4.937456"
CACHE=bf82a8fab8-6068a350-rowaligned
TOKREV=8b9717061fae09d5be814373d189919a62a9a00d
EXCLUDE_HOSTS="${EXCLUDE_HOSTS:-}"
SECRETS=abhishekr
TRACKING=1
I_C12=449487
EPOCH_STEPS=$((I_C12 / 16))   # 28,092
OUT_ROOT=/weka/olmo-3p5-post-checkpoints/abhishekr/h161-gpu

LR=5e-5
EXTRA_ARGS=""
DESC="ledger H161 GPU companion (draft)"
case "$ARM" in
    b1r) MODEL=/weka/olmo-3p5-post-checkpoints/bases/olmo35-small-mm-ckpt1-64k/step20000-lm-olmocore/model_and_optim
         HF_REF=/weka/olmo-3p5-post-checkpoints/bases/olmo35-small-mm-ckpt1-64k/h161-b1-step20000-c12seed
         LR=2e-4; EXTRA_ARGS="--extra_numpy_dirs /weka/olmo-3p5-post-checkpoints/abhishekr/h182/replay-b1c12r"
         OUT_ROOT=/weka/olmo-3p5-post-checkpoints/abhishekr/h182-gpu; DESC="ledger H182 b1-c12r-gpu"
         STEPS="${S_R:?S_R=<steps from H182 R4 prime>}"; EPOCHS=1; CKPT=$(((STEPS + 1) / 2)); HOURS=14 ;;
    c14f) MODEL=/weka/olmo-3p5-post-checkpoints/bases/olmo35-small-mm-ckpt1-64k/step20000-lm-olmocore/model_and_optim
         HF_REF=/weka/olmo-3p5-post-checkpoints/bases/olmo35-small-mm-ckpt1-64k/h161-b1-step20000-c12seed
         C=/weka/olmo-3p5-post-checkpoints/abhishekr/c14f
         LR=2e-4; EXTRA_ARGS="--extra_numpy_dirs ${C14F_ADDONS:-$C/cache/numpy_sft/7ea1dfa878-6068a350-rowaligned} $C/replay"
         OUT_ROOT=$C; DESC="ledger H202 c14f-b1"
         STEPS="${S_R:?S_R=<steps from H202 R4 prime>}"; EPOCHS=1; CKPT=$(((STEPS + 1) / 2)); HOURS=18 ;;
    sct|scn|scb) B=/weka/olmo-3p5-post-checkpoints/bases; H=/weka/olmo-3p5-post-checkpoints/abhishekr/tpu-posttrain/hf
         if [[ "$ARM" == scb ]]; then
             MODEL=$B/olmo35-small-mm-ckpt1-64k/step20000-lm-olmocore/model_and_optim
             HF_REF=$B/olmo35-small-mm-ckpt1-64k/h161-b1-step20000-c12seed
         elif [[ "$ARM" == sct ]]; then
             MODEL=$B/olmo35-small-mm-ckpt2-256k-tmax/step22320-lm-olmocore/model_and_optim
             HF_REF=$H/olmo35-small-mm-ckpt2-256k-tmax-step22320-base-h149-c12seed
         else
             MODEL=$B/olmo35-small-mm-ckpt2-256k-noagentic/step21159-lm-olmocore/model_and_optim
             HF_REF=$H/olmo35-small-mm-ckpt2-256k-noagentic-step21159-base-h149-c12seed
         fi
         [[ "$SEED" == 34521 ]] || { echo "s-c runs seed 34521 only" >&2; exit 1; }
         LR=2e-4; EXTRA_ARGS="--extra_numpy_dirs /weka/olmo-3p5-post-checkpoints/abhishekr/h182/replay-b1c12r"
         OUT_ROOT=/weka/olmo-3p5-post-checkpoints/abhishekr/s-c-gpu; DESC="ledger H196 s-c"
         STEPS="${S_R:?S_R=<steps from H196 R4 prime>}"; EPOCHS=2; CKPT=$((STEPS / 2)); HOURS=96 ;;
    rfn) B=/weka/olmo-3p5-post-checkpoints/bases; H=/weka/olmo-3p5-post-checkpoints/abhishekr/tpu-posttrain/hf
         MODEL=$B/olmo35-small-mm-ckpt2-256k-noagentic/step21159-lm-olmocore/model_and_optim
         HF_REF=$H/olmo35-small-mm-ckpt2-256k-noagentic-step21159-base-h149-c12seed
         [[ "$SEED" == 34521 ]] || { echo "c12rf runs seed 34521 only" >&2; exit 1; }
         F=/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c12/rf
         MIXER="$F/filtered/00000-dolci-think-clean-v1-en-dbv-5bd68837-c12a3-9707a865.parquet 1.0 \
$F/filtered/00001-nemotron-tool-oi-en-bd-825bdb83-c12a3-be9ec34a.parquet 0.862426 \
$F/filtered/00002-nemotron-sci-v2-h083sel-bd-16f9aaaa-c12a3-25035bd6.parquet 3.03277 \
$F/filtered/00003-nemotron-ifchat-v3-if-decontam-1fee8794-c12-4e2daf40.parquet 4.937456 \
$F/identity/identity.jsonl 1.0"
         CACHE="${RF_CACHE:?RF_CACHE=<the C12rf cache name from h210_cache.sh>}"; TOKREV=03c29652a9d74902fe9d39bc0ad211748c7e7ae6
         EXCLUDE_HOSTS="${EXCLUDE_HOSTS:-holmes-cs-aus-544}"
         LR=2e-4; EXTRA_ARGS="--extra_numpy_dirs /weka/olmo-3p5-post-checkpoints/abhishekr/h182/replay-b1c12r"
         OUT_ROOT=/weka/olmo-3p5-post-checkpoints/abhishekr/c12rf-gpu; DESC="ledger H210 c12rf"
         STEPS="${S_R:?S_R=<steps from H210 R4 prime>}"; EPOCHS=2; CKPT=$((STEPS / 2)); HOURS=48 ;;
    c16n|c16vs4|c16vs4id) # ledger H275 (c16-noag-half) and H307 (c16-vs4-id01): C16 (ledger H257's frozen manifest)
         # on noag at H182's half-epoch budget (S_R=18410, as H220's nh), rfn's base, HF reference, LR, replay dir and
         # tokenizer.
         B=/weka/olmo-3p5-post-checkpoints/bases; H=/weka/olmo-3p5-post-checkpoints/abhishekr/tpu-posttrain/hf
         MODEL=$B/olmo35-small-mm-ckpt2-256k-noagentic/step21159-lm-olmocore/model_and_optim
         HF_REF=$H/olmo35-small-mm-ckpt2-256k-noagentic-step21159-base-h149-c12seed
         [[ "$SEED" == 34521 ]] || { echo "$ARM runs seed 34521 only" >&2; exit 1; }
         F=/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c12/rf
         MIXER="/weka/olmo-3p5-post-checkpoints/chrisg/h257/c16/c16-dolci-2cb5a8ad.parquet 1.0 \
$F/filtered/00001-nemotron-tool-oi-en-bd-825bdb83-c12a3-be9ec34a.parquet 0.862426 \
$F/filtered/00002-nemotron-sci-v2-h083sel-bd-16f9aaaa-c12a3-25035bd6.parquet 3.03277 \
$F/filtered/00003-nemotron-ifchat-v3-if-decontam-1fee8794-c12-4e2daf40.parquet 4.937456 \
$F/identity/identity.jsonl 1.0"
         CACHE="${C16_CACHE:-3b590b5f7b-6068a350-rowaligned}"; TOKREV=03c29652a9d74902fe9d39bc0ad211748c7e7ae6
         LR=2e-4; EXTRA_ARGS="--extra_numpy_dirs /weka/olmo-3p5-post-checkpoints/abhishekr/h182/replay-b1c12r"
         OUT_ROOT=/weka/olmo-3p5-post-checkpoints/chrisg/c16-noag-gpu; DESC="ledger H275 c16-noag-half"; SECRETS=chrisg; TRACKING=0
         STEPS="${S_R:?S_R=<steps>; 18410 for H275/H307}"; EPOCHS=1; CKPT=$(((STEPS + 1) / 2)); HOURS=24
         if [[ "$ARM" == c16vs4 || "$ARM" == c16vs4id ]]; then
             # c16-vs4: c16n's recipe with the swapped Dolci parquet and a sixth source (new sources, weight 1.0).
             C16_DOLCI=/weka/olmo-3p5-post-checkpoints/chrisg/h257/c16/c16-dolci-2cb5a8ad.parquet
             if [[ "$ARM" == c16vs4id ]]; then
                 VD="${VS4_DOLCI_PARQUET:-/weka/olmo-3p5-post-checkpoints/chrisg/h275/vs4/c16-dolci-vs4.parquet}"
                 VN="${VS4_NEW_PARQUET:-/weka/olmo-3p5-post-checkpoints/chrisg/h275/vs4/vs4-new-sources.parquet}"
                 VI="${ID_THINK_PARQUET:-/weka/olmo-3p5-post-checkpoints/robertb/datasets/identity-sft-v1/identity-thinking-sft-v1.parquet}"
                 ID_THINK_SHA256="${ID_THINK_SHA256:-239e31cf367f8dd0e14acf6a206a299ef136984c0783c769581c3406bd10cbb7}"
             else
                 VD="${VS4_DOLCI_PARQUET:?VS4_DOLCI_PARQUET=<swapped Dolci parquet>}"
                 VN="${VS4_NEW_PARQUET:?VS4_NEW_PARQUET=<new-sources parquet>}"
             fi
             MIXER="${MIXER/$C16_DOLCI/$VD}"
             [[ "$MIXER" == "$VD 1.0 "* ]] || { echo "Dolci parquet not replaced in MIXER" >&2; exit 1; }
             MIXER="$MIXER $VN 1.0"
             if [[ "$ARM" == c16vs4id ]]; then
                 MIXER="$MIXER $VI 1.0"
             fi
             CACHE="${VS4_CACHE:-}"
             if [[ "$MODE" != tokenize && -z "$CACHE" ]]; then echo "VS4_CACHE=<name printed by the tokenize job> is required" >&2; exit 1; fi
             if [[ "$ARM" == c16vs4id ]]; then
                 OUT_ROOT=/weka/olmo-3p5-post-checkpoints/robertb/c16-vs4-id-gpu; DESC="ledger H307 c16-vs4-id01"; HOURS=48
                 SECRETS="${SECRETS_OVERRIDE:-robertb}"
                 HF_TOKEN_SECRET="${HF_TOKEN_SECRET:-HF_TOKEN}"
                 WORKSPACE="${WORKSPACE:-ai2/olmo-rl}"; WORKSPACE_TOK="${WORKSPACE_TOK:-ai2/olmo-rl}"
                 PRIORITY="${PRIORITY:-urgent}"
                 TRAIN_MIN_RUNTIME=8h; TRACKING="${TRACKING_OVERRIDE:-1}"; NO_WANDB_SECRET=0
                 LOCAL_CACHE="${LOCAL_CACHE:-1}"; DATA_WORKERS="${DATA_WORKERS:-16}"
             else
                 OUT_ROOT=/weka/olmo-3p5-post-checkpoints/chrisg/c16-vs4-gpu; DESC="ledger H275 c16-vs4"; HOURS=48
                 WORKSPACE="${WORKSPACE:-ai2/oe-olmo3p5-eval}"; PRIORITY="${PRIORITY:-urgent}"
                 TRAIN_MIN_RUNTIME=8h; NO_WANDB_SECRET=1
             fi
         fi ;;
    hero) STEPS=$((2 * EPOCH_STEPS)); EPOCHS=2; CKPT=$EPOCH_STEPS; HOURS=40 ;;
    ctrl) STEPS=16303; EPOCHS=1; CKPT=8152; HOURS=12 ;;
    *) echo "unknown arm $ARM" >&2; exit 1 ;;
esac
SAVE_EVERY="${SAVE_EVERY:-1000}"
RUN_NAME="h161gpu-${ARM}-s${SEED}"
[[ "$ARM" == b1r ]] && RUN_NAME="h182gpu-s${SEED}"
[[ "$ARM" == sct ]] && RUN_NAME="s-c-tmax-s${SEED}"
[[ "$ARM" == scn ]] && RUN_NAME="s-c-noag-s${SEED}"
[[ "$ARM" == scb ]] && RUN_NAME="s-c-b1-s${SEED}"
[[ "$ARM" == c14f ]] && RUN_NAME="c14f-s${SEED}"
[[ "$ARM" == rfn ]] && RUN_NAME="c12rf-noag-s${SEED}"
[[ "$ARM" == c16n ]] && RUN_NAME="c16-noag-half-s${SEED}"
[[ "$ARM" == c16vs4 ]] && RUN_NAME="c16-vs4-half-s${SEED}"
[[ "$ARM" == c16vs4id ]] && RUN_NAME="H307-c16-vs4-id01-s${SEED}"
case "$MODE" in
    smoke) STEPS=30; CKPT=1000000; SAVE_EVERY=1024; HOURS=1; RUN_NAME="${RUN_NAME}-smoke"
           MIN_RUNTIME="${MIN_RUNTIME:-10m}"; ENTRY=/tmp/h161_smoke_wrap.py; AUTO_RESUME="${AUTO_RESUME:-0}" ;;
    resume) STEPS=30; CKPT=1000000; SAVE_EVERY=10; HOLD_AT=19; HOURS=2; RUN_NAME="${RUN_NAME}-resume"
           MIN_RUNTIME="${MIN_RUNTIME:-5m}"; ENTRY=/tmp/h161_smoke_wrap.py; AUTO_RESUME="${AUTO_RESUME:-1}"
           MAX_RETRIES="${MAX_RETRIES:-1}" ;;
    train) MIN_RUNTIME="${MIN_RUNTIME:-${TRAIN_MIN_RUNTIME:-$([[ "$ARM" == c14f ]] && echo 45m || echo 1h)}}"; ENTRY=open_instruct/olmo_core_finetune.py; AUTO_RESUME="${AUTO_RESUME:-1}" ;;
    tokenize) RUN_NAME="${RUN_NAME}-tokenize"; MIN_RUNTIME="${MIN_RUNTIME:-8h}"; HOURS=14; AUTO_RESUME="${AUTO_RESUME:-1}"
           ENTRY=open_instruct/olmo_core_finetune.py; WORKSPACE="${WORKSPACE_TOK:-ai2/olmo-instruct}" ;;
    *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
TIMEOUT="${TIMEOUT:-${HOURS}h}"
TRACK_ARG=""; [[ "$TRACKING" == 1 ]] && TRACK_ARG="--with_tracking"
OUTPUT_DIR="$OUT_ROOT/$RUN_NAME"
DUMP_DIR="$OUTPUT_DIR/step1"

LCD_ARG=/weka/oe-adapt-default/allennlp/deletable_open_instruct_dataset_cache
[[ "${LOCAL_CACHE:-0}" == 1 && "$MODE" != tokenize ]] && LCD_ARG='$LCD'
ARGS="--model_name_or_path $MODEL --config_name scripts/train/debug/kda_hero_small_sft.json \
--tokenizer_name_or_path allenai/dolma2-tokenizer-olmo35 --tokenizer_revision $TOKREV \
--chat_template_name olmo35 --reserved_slot_tokens '<think>' '</think>' \
--row_aligned_parts --document_boundaries_from_metadata --max_seq_length 65536 \
--per_device_train_batch_size 1 --gradient_accumulation_steps 1 --learning_rate $LR --warmup_ratio 0.03 \
--weight_decay 0.0 --max_grad_norm 1.0 --num_epochs $EPOCHS --max_train_steps $STEPS --attn_implementation flash_2 \
--no_compile_model --activation_checkpointing_mode budget --activation_memory_budget 1 \
--checkpointing_steps $CKPT --ephemeral_save_interval $SAVE_EVERY --keep_last_n_checkpoints 2 --dist_timeout_hours 2 \
--no_save_async $TRACK_ARG --run_name $RUN_NAME --logging_steps 1 --mixer_list $MIXER \
--local_cache_dir $LCD_ARG \
--seed 33333 --data_loader_seed $SEED --output_dir $OUTPUT_DIR $EXTRA_ARGS"
if [[ -n "${RESUME_FROM:-}" ]]; then ARGS="$ARGS --resume_from_checkpoint $RESUME_FROM"; fi

BASE_RECEIPT="$(dirname "$MODEL")/RECEIPT.json"
PATCH=""
if [[ "$ARM" == c14f ]]; then
    # H202's add-on parts 0005 and 0007 end with a row that has no trailing EOS (a final tool call). With
    # --document_boundaries_from_metadata the packer takes rows from the csv.gz, so the image's final-EOS guard only
    # matters to the EOS scan: skip it under metadata boundaries, in the container (exit 6 if the line moved).
    PATCH="sed -i 's/^        if int(tokens\[-1\]) != tokenizer.eos_token_id:/        if not require_metadata and int(tokens[-1]) != tokenizer.eos_token_id:/' open_instruct/olmo_core_finetune.py
grep -c 'if not require_metadata and int(tokens' open_instruct/olmo_core_finetune.py || exit 6
sha256sum open_instruct/olmo_core_finetune.py"
fi
WAIT="$PATCH
for i in \$(seq 1 ${WAIT_FOR_BASE:-0}); do [ -f $BASE_RECEIPT ] && break; sleep 60; done
[ -f $BASE_RECEIPT ] || { echo H161-NO-BASE $BASE_RECEIPT; exit 3; }
sha256sum $BASE_RECEIPT"
if [[ ("$ARM" == c16vs4 || "$ARM" == c16vs4id) && "$MODE" != tokenize ]]; then
    # The trainer tokenizes on the GPU nodes if its cache is missing; fail first instead.
    NC=/weka/oe-adapt-default/allennlp/deletable_open_instruct_dataset_cache/numpy_sft/$CACHE
    WAIT="$WAIT
for i in \$(seq 1 ${WAIT_FOR_CACHE:-0}); do [ -f $NC/dataset_statistics.json ] && [ -f $NC/dataset_statistics.txt ] && { sleep 60; break; }; echo H161-WAIT-CACHE \$i; sleep 60; done
[ -f $NC/dataset_statistics.json ] || { echo H161-NO-CACHE $NC; exit 3; }
ls $NC | head -3"
    if [[ "${LOCAL_CACHE:-0}" == 1 ]]; then
        WAIT="$WAIT
LCD=/weka/oe-adapt-default/allennlp/deletable_open_instruct_dataset_cache
NEED=\$(find $NC -type f -printf '%s\\n' | awk '{s+=\$1} END {printf \"%.0f\\n\", s}'); FREE=\$(df -B1 --output=avail /tmp | tail -1); echo H161-LOCAL-CACHE need \$NEED free \$FREE
if [ \$FREE -gt \$((NEED + 64*1024*1024*1024)) ]; then
  mkdir -p /tmp/h161c/numpy_sft && T0=\$(date +%s) && mkdir -p /tmp/h161c/numpy_sft/$CACHE && (cd $NC && find . -type f -printf '%P\\n' | xargs -P 32 -I{} sh -c 'mkdir -p \"\$(dirname \"/tmp/h161c/numpy_sft/$CACHE/{}\")\" && cp \"{}\" \"/tmp/h161c/numpy_sft/$CACHE/{}\"') && GOT=\$(find /tmp/h161c/numpy_sft/$CACHE -type f -printf '%s\\n' | awk '{s+=\$1} END {printf \"%.0f\\n\", s}') && [ \$GOT = \$NEED ] && LCD=/tmp/h161c && echo H161-LOCAL-CACHE copied \$GOT bytes in \$(( \$(date +%s) - T0 ))s || echo H161-LOCAL-CACHE copy-failed, using WEKA
else echo H161-LOCAL-CACHE no-space, using WEKA; fi
echo H161-LCD \$LCD"
    fi
    if [[ -n "${DATA_WORKERS:-}" ]]; then
        WAIT="$WAIT
sed -i 's/num_workers=4,/num_workers=$DATA_WORKERS,/' open_instruct/olmo_core_finetune.py && grep -q 'num_workers=$DATA_WORKERS,' open_instruct/olmo_core_finetune.py && echo H161-DATA-WORKERS $DATA_WORKERS || { echo H161-WORKERS-PATCH-FAILED; exit 2; }"
    fi
fi
TORCHRUN="torchrun --nnodes=2 --node_rank=\$BEAKER_REPLICA_RANK --master_addr=\$BEAKER_LEADER_REPLICA_HOSTNAME \
--master_port=29400 --nproc_per_node=8 $ENTRY $ARGS"
if [[ "$MODE" == resume ]]; then
    WRAP=$(gzip -9c "$HERE/h161_smoke_wrap.py" | base64 | tr -d '\n')
    CMD="set -uo pipefail
printf %s '$WRAP' | base64 -d | gunzip > /tmp/h161_smoke_wrap.py
sha256sum /tmp/h161_smoke_wrap.py
echo H161-JOB-START \$(date -u +%FT%TZ) job \$BEAKER_JOB_ID replica \$BEAKER_REPLICA_RANK
ls -d $OUTPUT_DIR/step* 2>/dev/null
$WAIT
$TORCHRUN; RC=\$?
echo H161-TRAIN-EXIT \$RC \$(date -u +%FT%TZ)
exit \$RC"
    EXTRA_ENV='{"name": "H161_BATCH_HASH", "value": "1"}, {"name": "H161_HOLD_AT_STEP", "value": "'"$HOLD_AT"'"},
    {"name": "H161_NO_FINAL_SAVE", "value": "1"},'
elif [[ "$MODE" == smoke ]]; then
    WRAP=$(gzip -9c "$HERE/h161_smoke_wrap.py" | base64 | tr -d '\n')
    REFCE=$(gzip -9c "$HERE/h161_refce.py" | base64 | tr -d '\n')
    # Replica 0 runs the HF reference after training exits, on GPU 0, as H134's run_gpu.sh does on B300
    # (cu130 torch, a CUDA 13 ptxas for triton). A failed training still gets its reference if every rank dumped.
    # Exit: training's code if it failed; else 4 if the reference failed, 5 if a rank dump is missing.
    CMD="set -uo pipefail
printf %s '$WRAP' | base64 -d | gunzip > /tmp/h161_smoke_wrap.py
printf %s '$REFCE' | base64 -d | gunzip > /tmp/h161_refce.py
sha256sum /tmp/h161_smoke_wrap.py /tmp/h161_refce.py
echo H161-JOB-START \$(date -u +%FT%TZ)
$WAIT
echo H161-BASE-READY \$(date -u +%FT%TZ)
$TORCHRUN; RC=\$?
echo H161-TRAIN-EXIT \$RC \$(date -u +%FT%TZ)
if [ \"\$BEAKER_REPLICA_RANK\" = 0 ]; then
  N=\$(ls $DUMP_DIR/rank*.npz 2>/dev/null | wc -l); echo H161-DUMPS \$N
  if [ \"\$N\" = 16 ]; then
    G=\$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); echo GPU \$G
    command -v curl >/dev/null || (apt-get update -qq && apt-get install -y -qq curl >/dev/null)
    command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; export PATH=\$HOME/.local/bin:\$PATH; }
    IDX=https://download.pytorch.org/whl/cu128
    if echo \"\$G\" | grep -q B300; then
      IDX=https://download.pytorch.org/whl/cu130; PX=''
      for c in /usr/local/cuda/bin/ptxas /usr/local/cuda-13*/bin/ptxas; do [ -x \"\$c\" ] && \"\$c\" --help 2>&1 | grep -q sm_103a && { PX=\$c; break; }; done
      if [ -z \"\$PX\" ]; then uv venv -q --python 3.12 /tmp/nvcc13 && uv pip install -q --python /tmp/nvcc13/bin/python 'nvidia-cuda-nvcc==13.0.*'; PX=\$(find /tmp/nvcc13 -name ptxas -type f | head -1); chmod +x \"\$PX\"; fi
      echo PTXAS \$PX; export TRITON_PTXAS_PATH=\$PX
    fi
    cd /tmp && CUDA_VISIBLE_DEVICES=0 uv run --no-project --python 3.12 --index \$IDX --index-strategy unsafe-best-match --with torch==2.9.1 --with transformers==4.57.6 --with numpy --with accelerate --with flash-linear-attention python /tmp/h161_refce.py $DUMP_DIR $HF_REF $DUMP_DIR/refce.json
    RR=\$?; echo H161-REFCE-EXIT \$RR
    [ \"\$RC\" = 0 ] && [ \"\$RR\" != 0 ] && RC=4
  else
    [ \"\$RC\" = 0 ] && RC=5
  fi
fi
exit \$RC"
    EXTRA_ENV='{"name": "H161_DUMP_DIR", "value": "'"$DUMP_DIR"'"}, {"name": "H161_NO_FINAL_SAVE", "value": "1"},
    {"name": "H161_BATCH_HASH", "value": "1"},'
elif [[ "$MODE" == tokenize ]]; then
    STATS_PATCH=$(gzip -9c "$HERE/tok_stats_patch.py" | base64 | tr -d '\n')
    COUNT_PATCH=$(gzip -9c "$HERE/tok_count_patch.py" | base64 | tr -d '\n')
    COLLECT_PATCH=$(gzip -9c "$HERE/tok_collect_patch.py" | base64 | tr -d '\n')
    ROWCACHE_PATCH=$(gzip -9c "$HERE/tok_row_cache_patch.py" | base64 | tr -d '\n')
    ROWCACHE_ROOT="${TOK_ROW_CACHE:-/weka/olmo-3p5-post-checkpoints/chrisg/token-row-cache}"
    # TOK_CPU_COUNT pins BEAKER_ASSIGNED_CPU_COUNT (open-instruct's num_proc), so the Hugging Face map cache can reuse
    # shards of an earlier build with the same value; one thread per process. Neither changes the cache name or contents.
    PIN=""
    if [[ -n "${TOK_CPU_COUNT:-}" ]]; then
        PIN="export BEAKER_ASSIGNED_CPU_COUNT=$TOK_CPU_COUNT RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; echo H161-PINNED-CPU \$BEAKER_ASSIGNED_CPU_COUNT
"
    fi
    SHACHK=""
    if [[ "$ARM" == c16vs4 || "$ARM" == c16vs4id ]]; then
        [[ -z "${VS4_DOLCI_SHA256:-}" ]] || SHACHK="$SHACHK
echo '$VS4_DOLCI_SHA256  $VD' | sha256sum -c - || { echo H161-SHA-MISMATCH dolci; exit 4; }"
        [[ -z "${VS4_NEW_SHA256:-}" ]] || SHACHK="$SHACHK
echo '$VS4_NEW_SHA256  $VN' | sha256sum -c - || { echo H161-SHA-MISMATCH new; exit 4; }"
        [[ "$ARM" != c16vs4id || -z "${ID_THINK_SHA256:-}" ]] || SHACHK="$SHACHK
echo '$ID_THINK_SHA256  $VI' | sha256sum -c - || { echo H161-SHA-MISMATCH id_think; exit 4; }"
    fi
    CMD="${PIN}F=open_instruct/numpy_dataset_conversion.py$SHACHK
sed -i 's/train_dataset_iter = train_dataset.select(range(min(start_idx, total_samples), total_samples))/train_dataset_iter = train_dataset.select(range(min(start_idx, total_samples), total_samples)) if start_idx < total_samples else train_dataset.select([])/' \$F
grep -q 'else train_dataset.select(\[\])' \$F || { echo H161-PATCH-FAILED; exit 2; }
printf %s '$STATS_PATCH' | base64 -d | gunzip > /tmp/tok_stats_patch.py && python /tmp/tok_stats_patch.py \$F || { echo H161-STATS-PATCH-FAILED; exit 2; }
printf %s '$COUNT_PATCH' | base64 -d | gunzip > /tmp/tok_count_patch.py && python /tmp/tok_count_patch.py . || { echo H161-COUNT-PATCH-FAILED; exit 2; }
printf %s '$COLLECT_PATCH' | base64 -d | gunzip > /tmp/tok_collect_patch.py && python /tmp/tok_collect_patch.py \$F && grep -q '_prepare_arrow_batch(' \$F || { echo H161-COLLECT-PATCH-FAILED; exit 2; }
printf %s '$ROWCACHE_PATCH' | base64 -d | gunzip > /tmp/tok_row_cache_patch.py && python /tmp/tok_row_cache_patch.py . && grep -q 'token_row_cache.cached_map(' open_instruct/dataset_transformation.py && python -c 'import sys; sys.exit(open(sys.argv[1], \"rb\").read() != open(sys.argv[2], \"rb\").read())' /tmp/tok_row_cache_patch.py open_instruct/token_row_cache.py || { echo H161-ROWCACHE-PATCH-FAILED; exit 2; }
echo H161-ROWCACHE TOK_ROW_CACHE=\$TOK_ROW_CACHE
echo H161-TOKENIZE-START \$(date -u +%FT%TZ)
python $ENTRY $ARGS --cache_dataset_only 2>&1 | tee /tmp/tokenize.log; RC=\${PIPESTATUS[0]}
NC=\$(grep -aoE '(numpy format at|files already present at) [^ ;]+' /tmp/tokenize.log | tail -1 | awk '{print \$NF}' | xargs -r basename)
echo H161-NUMPY-CACHE \$NC
ls -la /weka/oe-adapt-default/allennlp/deletable_open_instruct_dataset_cache/numpy_sft/ | tail -5
echo H161-TOKENIZE-EXIT \$RC \$(date -u +%FT%TZ); exit \$RC"
    EXTRA_ENV='{"name": "TOK_ROW_CACHE", "value": "'"$ROWCACHE_ROOT"'"},'
else
    CMD="$WAIT
$TORCHRUN"
    EXTRA_ENV=""
fi

SPEC=$(mktemp -t h161spec.XXXXXX)
HOSTS=""
if [[ -n "$EXCLUDE_HOSTS" ]]; then
    HOSTS=$(beaker cluster nodes ai2/holmes --format json | python3 -c "import json, sys
ex = sys.argv[1].split()
print(' '.join(sorted(h for h in (n['hostname'] for n in json.load(sys.stdin)) if h.split('.')[0] not in ex)))" "$EXCLUDE_HOSTS")
    [[ -n "$HOSTS" ]] || { echo "no holmes hosts left after excluding $EXCLUDE_HOSTS" >&2; exit 1; }
fi
HOSTS="$HOSTS" CMD="$CMD" python3 - "$SPEC" <<EOF
import json, os, sys
env = [
    {"name": "OLMO_SHARED_FS", "value": "1"},
    {"name": "HF_HOME", "value": "/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c11/hf_cache/huggingface"},
    {"name": "HF_DATASETS_CACHE", "value": "/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c11/hf_cache/huggingface"},
    {"name": "HF_HUB_CACHE", "value": "/weka/oe-training-default/ai2-llm/checkpoints/abhishekr/c11/hf_cache/hub"},
    {"name": "NCCL_DEBUG", "value": "ERROR"},
    {"name": "NCCL_SOCKET_IFNAME", "value": "ib"},
    {"name": "NCCL_IB_HCA", "value": "^=mlx5_bond_0"},
    $EXTRA_ENV
    {"name": "HF_TOKEN", "secret": "${HF_TOKEN_SECRET:-${SECRETS}_HF_TOKEN}"},
    $([[ "${NO_WANDB_SECRET:-0}" == 1 ]] || echo "{\"name\": \"WANDB_API_KEY\", \"secret\": \"${SECRETS}_WANDB_API_KEY\"},")
    $([[ "${TRACKING:-0}" == 1 ]] && echo "{\"name\": \"WANDB_RUN_GROUP\", \"value\": \"$RUN_NAME\"}," || true)
    {"name": "BEAKER_TOKEN", "secret": "${SECRETS}_BEAKER_TOKEN"},
]
if "$CACHE":
    env.insert(1, {"name": "EXPECTED_NUMPY_CACHE", "value": "$CACHE"})
task = {
    "name": "$RUN_NAME",
    "image": {"beaker": "$IMAGE"},
    "command": ["/bin/bash", "-c"],
    "arguments": [os.environ["CMD"]],
    "envVars": env,
    "datasets": [{"mountPath": f"/weka/{b}", "source": {"weka": b}} for b in
                 ("oe-adapt-default", "oe-training-default", "olmo-3p5-checkpoints", "olmo-3p5-post-checkpoints")],
    "result": {"path": "/output"},
    "resources": {"gpuCount": 8, "sharedMemory": "10GiB"},
    "context": {"priority": "${PRIORITY:-high}", "minRuntime": "$MIN_RUNTIME", "autoResume": "$AUTO_RESUME" == "1"},
    "constraints": {"hostname": os.environ["HOSTS"].split()} if os.environ["HOSTS"] else {"cluster": ["ai2/holmes"]},
    "replicas": 2,
    "leaderSelection": True,
    "hostNetworking": True,
    "propagateFailure": True,
    "propagatePreemption": True,
    "synchronizedStartTimeout": "10m",
    "timeout": "$TIMEOUT",
}
spec = {"version": "v2", "budget": "ai2/oe-other",
        "description": "$DESC: $RUN_NAME, $STEPS steps, 2x8 B300, seq 65536, lr $LR",
        "tasks": [task]}
if int("${MAX_RETRIES:-0}"):
    spec["retry"] = {"allowedTaskRetries": int("${MAX_RETRIES:-0}")}
if "$MODE" == "tokenize":
    for k in ("replicas", "leaderSelection", "hostNetworking", "propagateFailure", "propagatePreemption", "synchronizedStartTimeout"):
        task.pop(k)
    task["resources"] = {"cpuCount": 64, "memory": "${TOK_MEMORY:-300GiB}"}
    task["constraints"] = {"cluster": ["ai2/hammond", "ai2/phobos", "ai2/saturn", "ai2/neptune", "ai2/jupiter"]}
json.dump(spec, open(sys.argv[1], "w"), indent=1)
EOF
if [[ "${DRY_RUN:-0}" == 1 ]]; then cat "$SPEC"; exit 0; fi
beaker experiment create "$SPEC" --workspace "${WORKSPACE:-ai2/olmo-instruct}" --name "$RUN_NAME-$(date +%m%d%H%M)"
