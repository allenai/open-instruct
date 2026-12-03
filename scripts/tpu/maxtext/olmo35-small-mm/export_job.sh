#!/bin/bash
# Beaker job body (one 8-GPU node with a few TB of RAM, e.g. ai2/holmes; OLMo-core training image): export a MaxText
# Olmo 3.5 Small (A4B) multimodal SFT checkpoint to an OLMo-core DCP and verify it.
#
#   export_job.sh ITEMS DCP_OUT BATCH_DIR WORK_DIR [STAGES]
#     ITEMS      staged MaxText trainer items dir (params.params.* zarr v2, LM + vision_encoder), job-visible
#     DCP_OUT    new OLMo-core step dir (model_and_optim/ model.* fp32 + config.json); never overwritten
#     BATCH_DIR  build_parity_batch.py output
#     WORK_DIR   logs, CE results, the bf16 olmo-core-export used for the sanity generations
#     STAGES     [convert verify mtce occe export sanity]
# Stages (each writes WORK_DIR/<stage>.log; a stage that fails stops the job):
#   convert  MaxText's convert_olmo35_multimodal_ckpt --mode maxtext_to_olmo_core (validate=true: its own per-layer
#            round trip must be exact) through ../olmo35-mm/fast_maxtext_loader.py, with OLMO_CONFIG (make_oc_config.py)
#   verify   ../olmo35-mm/verify_roundtrip.py: the DCP read back and converted to MaxText == the items, bitwise
#   mtce     mt_forward_ce.py: MaxText CPU fp32 CE on the parity batch (started in the background with convert)
#   occe     oc_forward_ce.py --mode fp32 (4 GPUs), bf16, bf16_router_fp32: OLMo-core GPU CE on the same batch
#   export   OLMo-core's export_multimodal_olmoddp.py --verify (bf16, the vision suite's olmo-core-export) -> WORK_DIR
#   sanity   ../../eval/olmo35_mm/sanity_vlm.py on that export (olmo_core_vlm, the vision suite's provider)
# Env: CPU_PY (venv with MaxText @ the hero's commit, OLMo-core #942, jax[cpu], CPU torch), MAXTEXT_SRC,
#      OLMO_CORE_DIR, OLMO_EVAL_DIR, OLMO_CONFIG, OLMO35_TOKENIZER, SANITY_IMAGE.
set -uo pipefail
ITEMS=${1:?}; DCP=${2:?}; BATCH=${3:?}; WORK=${4:?}
STAGES=${5:-convert verify mtce occe export sanity}
HERE=$(cd "$(dirname "$0")" && pwd)
MM=$HERE/../olmo35-mm
OC=${OLMO_CORE_DIR:?}; OE=${OLMO_EVAL_DIR:?}; CFG=${OLMO_CONFIG:?}
MAXTEXT_SRC=${MAXTEXT_SRC:?}
TOK=${OLMO35_TOKENIZER:-/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170}
IMG=${SANITY_IMAGE:-/weka/oe-training-default/jasonr/mmsft-eval/tpu/sanity/coco_153632.jpg}
mkdir -p "$WORK"
has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "C18MM $(date -u +%FT%TZ) $*"; }
log START stages="$STAGES"; nproc; free -g | head -2; nvidia-smi -L || true
# CPU_PY unset: build the CPU venv on the node's local disk (build_venv.sh; MT_REQS = MaxText's requirements list)
if [[ -z ${CPU_PY:-} ]]; then
  LOCAL=${LOCAL_DIR:-/tmp/c18mm}; mkdir -p "$LOCAL"
  log "building CPU venv in $LOCAL/venv"
  UV_CACHE_DIR=$LOCAL/uvcache UV_PYTHON_INSTALL_DIR=$LOCAL/uvpython bash "$HERE/build_venv.sh" "$LOCAL/venv" \
    "$(dirname "$MAXTEXT_SRC")" "$OC" "${MT_REQS:?}" > "$WORK/venv.log" 2>&1 || { log VENV-FAIL; tail -20 "$WORK/venv.log"; exit 6; }
  CPU_PY=$LOCAL/venv/bin/python; grep VENV-OK "$WORK/venv.log"
fi
cpu() { env JAX_PLATFORMS=cpu PYTHONPATH="$MM:$HERE:$MAXTEXT_SRC" "$CPU_PY" "$@"; }

if has mtce; then
  log "mtce start (background)"
  ( cpu "$HERE/mt_forward_ce.py" "$ITEMS" "$BATCH/maxtext_batch.npz" "$WORK/mtce.json" > "$WORK/mtce.log" 2>&1
    echo "MTCE-EXIT $?" >> "$WORK/mtce.log" ) &
  MTCE_PID=$!
fi
if has convert; then
  [[ -e $DCP ]] && { log "$DCP exists; not overwriting"; exit 2; }
  mkdir -p "$(dirname "$DCP")"
  log convert start
  cpu "$MM/fast_maxtext_loader.py" --mode maxtext_to_olmo_core --maxtext_items_path "$ITEMS" --output_path "$DCP" \
    --olmo_config_path "$CFG" --validate true --save_overwrite false > "$WORK/convert.log" 2>&1
  rc=$?; tail -3 "$WORK/convert.log"
  grep -q "roundtrip_max_abs_diff': 0.0" "$WORK/convert.log" && [[ $rc == 0 ]] || { log "CONVERT-FAIL rc=$rc"; exit 3; }
  printf '{"items": "%s", "olmo_core_config": "%s", "converted": "%s"}\n' "$ITEMS" "$CFG" "$(date -u +%FT%TZ)" > "$DCP/TPU_SOURCE.json"
  log CONVERT-OK; du -sh "$DCP"
fi
if has verify; then
  log verify start
  cpu "$MM/verify_roundtrip.py" "$DCP" "$ITEMS" --out "$DCP/roundtrip.json" > "$WORK/verify.log" 2>&1
  rc=$?; tail -2 "$WORK/verify.log"
  [[ $rc == 0 ]] && touch "$DCP/ROUNDTRIP_BITWISE_OK" && log VERIFY-OK || { log "VERIFY-FAIL rc=$rc"; exit 4; }
fi

if has occe || has export || has sanity; then
  log "gpu env"
  pip install -q -e "${OC}[fla,kernel-fun]" 2>&1 | tail -1
  pip install -q "flash-linear-attention==0.5.2" "omegaconf>=2.4.0.dev10,<2.5.0" "rich>=13.7,<15" prometheus_client 2>&1 | tail -1
  export PYTHONPATH=$OE/src:$OC/src OMP_NUM_THREADS=16
fi
if has occe; then
  # GPUs per run from the GPU memory: fp32 holds 292 GB of weights, bf16 146 GB (B300 288 GB: 4 / 2; H100 80 GB: 8 / 4; a
  # fp32 run on 5 H100s ran GPU 0 out of memory in fla's KDA autotuning)
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  NG=$(nvidia-smi -L | wc -l)
  for mode in ${OCCE_MODES:-fp32 bf16 bf16_router_fp32}; do
    need=600000; [[ $mode != fp32 ]] && need=250000  # headroom: GPU 0 also holds the ViT, connector, embeddings
    g=$(( (need + MEM - 1) / MEM )); [[ $mode == fp32 ]] && (( g < 4 )) && g=4; (( g > NG )) && g=$NG
    log "occe $mode start"
    off=(); [[ $mode == fp32 && -n ${OCCE_FP32_OFFLOAD:-1} ]] && off=(--offload) && g=1
    python "$HERE/oc_forward_ce.py" "$DCP" "$BATCH" "$WORK/occe_$mode.json" --mode $mode --gpus $g "${off[@]}" > "$WORK/occe_$mode.log" 2>&1
    log "occe $mode exit $?"; grep OCCE "$WORK/occe_$mode.log" | tail -8
  done
fi
if [[ -n ${MTCE_PID:-} ]]; then log "waiting for mtce"; wait $MTCE_PID; grep -E "MTCE" "$WORK/mtce.log" | tail -8; fi
if [[ -f $WORK/mtce.json ]]; then
  for mode in fp32 bf16 bf16_router_fp32; do
    [[ -f $WORK/occe_$mode.json ]] && python3 "$HERE/compare_ce.py" "$WORK/mtce.json" "$WORK/occe_$mode.json" --out "$WORK/compare_$mode.json"
  done
fi
if has export; then
  log export start
  (cd "$OC" && OMP_NUM_THREADS=32 python src/scripts/export_multimodal_olmoddp.py "$DCP" "$WORK/olmo-core-export" --verify) > "$WORK/export.log" 2>&1
  grep -E "Verified|Wrote|Error" "$WORK/export.log" | tail -3
  grep -q "Verified all" "$WORK/export.log" && touch "$WORK/olmo-core-export/VERIFIED_OK" && log EXPORT-OK || { log EXPORT-FAIL; exit 5; }
fi
if has sanity && (( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) < 200000 )); then
  log "sanity skipped: olmo_core_vlm serves the bf16 model (146 GB) on one GPU; run scripts/eval/olmo35_mm/sanity_job.sh on a B300 node"
  STAGES=${STAGES/sanity/}
fi
if has sanity; then
  log sanity start
  CUDA_VISIBLE_DEVICES=0 python "$HERE/../../../eval/olmo35_mm/sanity_vlm.py" "$IMG" "$TOK" "$WORK/olmo-core-export" > "$WORK/sanity.log" 2>&1
  log "sanity exit $?"; grep -E "SANITY|==" "$WORK/sanity.log"
fi
log DONE
