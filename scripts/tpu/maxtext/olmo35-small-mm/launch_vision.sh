#!/bin/bash
# The full-split multimodal vision suite (olmo-post-training-ledger docs/vision-evals.md) on one OLMo-core
# olmo-core-export, through olmo-eval's olmo_core_vlm provider: the same olmo-eval command as olmo-eval's
# scripts/olmo35_mmsft/eval_vision.sh (which run_eval.sh drives at LIMIT=500), with
#   - full splits (no limit), except VQA v2 at its first 5,000 items (mmsft_vqa2__n5000; the docs' full-split suite)
#   - experiment names NAME-<tag>, a min runtime (Beaker may not preempt before it) in place of --no-preemptible
#     (olmo-eval refuses both), the workspace's own budget unless BUDGET is set.
#   launch_vision.sh NAME EXPORT_DIR
# Jobs: docs24 (chart_qa doc_qa text_vqa info_qa at max_crops=24), core (ai2d countbench_qa real_world_qa),
#       caption (dense_caption, PixMo-Cap test, GPT-4o judge), point (pixmo_points_eval_mp, sa_co_gold_point_4k_mp),
#       count (pixmo_count, validation), ocr (olmocr_bench, cc_ocr_multi_scene_en); default JOBS = the first four.
#       vqa2 (vqa2, limit 5000), list (mmmu muir_bench mmiu blink mmmu_pro); single-task jobs tagged by task name:
#       pixmo_points_eval_mp, sa_co_gold_point_4k_mp, olmocr_bench, cc_ocr_multi_scene_en.
# Env: OLMO_EVAL_DIR [/root/olmo-eval-wt-mmsft]: a clean checkout of allenai/olmo-eval jasonr/olmo-core-vlm-olmo35
#      (PR #458; pushed, clean: the job runs its HEAD), OLMO_CORE_SHA [fb5e3031: OLMo-core #942 head],
#      WORKSPACE [ai2/olmo-instruct], PRIORITY [urgent], CLUSTER [ai2/holmes], GPUS [4], TIMEOUT [24h],
#      MIN_RUNTIME [24h], GROUP, BUDGET, JOBS [docs24 core vqa2 list], DRY_RUN=1.
# Prints "<tag> <experiment id>" per launched job.
set -uo pipefail
NAME=${1:?usage: launch_vision.sh NAME EXPORT_DIR}; MODEL=${2:?}; MODEL=${MODEL%/}
OE=${OLMO_EVAL_DIR:-/root/olmo-eval-wt-mmsft}
OLMO_CORE_SHA=${OLMO_CORE_SHA:-fb5e30318a4d55bf1c87d0618bb5d11480d31f24}  # OLMo-core #942 head with #997/#998 (cached decoding for Small)
WORKSPACE=${WORKSPACE:-ai2/olmo-instruct}; PRIORITY=${PRIORITY:-urgent}; CLUSTER=${CLUSTER:-ai2/holmes}  # holmes only: each worker holds the whole bf16 model (~146 GB) on one GPU (B300); 80 GB H100s (jupiter) OOM
GPUS=${GPUS:-4}; TIMEOUT=${TIMEOUT:-24h}; MIN_RUNTIME=${MIN_RUNTIME:-8h}  # holmes caps min_runtime at 8h
GROUP=${GROUP:-olmo35-mmsft-eval}
JOBS=${JOBS:-docs24 core vqa2 list}
TOK=${OLMO35_TOKENIZER:-/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170}
[[ -z $(git -C "$OE" status --porcelain --untracked-files=no) ]] || { echo "olmo-eval checkout $OE is dirty" >&2; exit 2; }
export OLMO_EVAL_EXTRA_WEKA_BUCKETS=${OLMO_EVAL_EXTRA_WEKA_BUCKETS:-olmo-3p5-post-checkpoints}
BUD=(); [[ -n ${BUDGET:-} ]] && BUD=(-B "$BUDGET")
DRY=(--yes); [[ -n ${DRY_RUN:-} ]] && DRY=(--dry-run)
for spec in "docs24|chart_qa doc_qa text_vqa info_qa|max_crops=24|" "core|ai2d countbench_qa real_world_qa||" \
  "vqa2|vqa2||5000" "list|mmmu muir_bench mmiu blink mmmu_pro||" \
  "caption|dense_caption||" "point|pixmo_points_eval_mp sa_co_gold_point_4k_mp||" "count|pixmo_count||" \
  "ocr|olmocr_bench cc_ocr_multi_scene_en||" \
  "pixmo_points_eval_mp|pixmo_points_eval_mp||" "sa_co_gold_point_4k_mp|sa_co_gold_point_4k_mp||" \
  "olmocr_bench|olmocr_bench||" "cc_ocr_multi_scene_en|cc_ocr_multi_scene_en||"; do
  IFS='|' read -r tag tasks kw limit <<< "$spec"
  [[ " $JOBS " == *" $tag "* ]] || continue
  args=()
  for t in $tasks; do args+=(-t "$t"); [[ -n $limit ]] && args+=(-o "limit=$limit"); done
  prov=(); for k in $kw; do prov+=(-o "provider.kwargs.$k"); done
  # dense_caption's GPT-4o judge needs an OpenAI key (Beaker secret, the user's own).
  SEC=(); [[ $tag == caption ]] && SEC=(--secret-env "${OPENAI_SECRET:-jasonr_OPENAI_API_KEY}:OPENAI_API_KEY")
  log=$(mktemp)
  (cd "$OE" && PYTHONPATH=$OE/src "${OLMO_EVAL_PY:-/root/olmo-eval/.venv/bin/python}" -c "from olmo_eval.cli import main; main()" \
    beaker launch -n "$NAME-$tag" -m "$MODEL" "${args[@]}" \
    --harness default -o provider.kind=olmo_core_vlm -o provider.num_instances="$GPUS" "${prov[@]}" \
    -o provider.kwargs.prompt_format=olmo35 -o "provider.tokenizer=$TOK" -o provider.kwargs.thinking=generate \
    -o "provider.package=https://github.com/allenai/OLMo-core.git@$OLMO_CORE_SHA" \
    -o 'provider.dependencies=["flash-linear-attention==0.5.2"]' \
    -c "$CLUSTER" --gpus "$GPUS" -p "$PRIORITY" --min-runtime "$MIN_RUNTIME" -T "$TIMEOUT" \
    -w "$WORKSPACE" "${BUD[@]}" -g "$GROUP" \
    --env OLMO_EVAL_PROVIDER_INIT_TIMEOUT=3600 --env OMP_NUM_THREADS=8 \
    "${SEC[@]}" --no-save-requests --no-follow "${DRY[@]}") > "$log" 2>&1
  rc=$?
  id=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE '01[A-Z0-9]{24}' | head -1)
  echo "$tag ${id:-NONE} rc=$rc log=$log"
done
