#!/bin/bash
# The benchmarks H322-H324 report beside the 18-benchmark suite, on one olmo-core-export, with the provider settings
# of the 24-crop suite that H318 and H319 are read on (h319/chain/vision/launch_vision_24c.sh, itself a copy of
# Rustin's launcher for v5): olmo_core_vlm, 24 crops, prompt_format olmo35, thinking=generate, the same OLMo-core commit.
#   launch_vision_extras_24c.sh MODEL_TAG MODEL_PATH OUT_FILE [--dry-run]
# Tags (TAGS selects; default all four):
#   charxiv    charxiv_reasoning                       (the 1,000 reasoning questions; judge gpt-4o-2024-08-06, needs
#              the OpenAI secret). Run at the suite's reasoning settings (16,384 new tokens, T 0.6, top-p 0.95, as its
#              cot_* tags): at the tasks' default of 1,024 tokens the model's reasoning is cut off before an answer. On
#              v5's first baseline job (2026-12-30) 574 of the 1,000 reasoning answers and 821 of the 4,000 descriptive
#              ones ran past 2,500 characters and scored 1.7% and 47%, against 53% and 86% for the rest.
#              The judge's grades are kept in CHARXIV_CACHE (on weka), so a restarted job does not pay for them twice.
#   charxiv_desc  charxiv_descriptive                  (the 4,000 descriptive questions, same settings). NOT in the
#              default TAGS: at these settings a batch of 32 takes 14 to 68 minutes, so both tasks together need about
#              14 h on 8 GPUs, past the 8 h a high-priority job is safe from preemption; two such jobs were preempted
#              at 8 h on 2027-01-01 and would have restarted from zero. The reasoning split alone takes about 3 h.
#   mathvista  math_vista:offline                      (deterministic answer extraction, no API. NOT the default
#              math_vista task: its extractor calls gpt-4-0613, which OpenAI has retired, so 611 of 1,000 answers got a
#              scoring error and counted 0 on v5's first baseline job, 2026-12-30. rescore_mathvista_offline.py applies
#              the same scorer to a job's saved answers.)
#   omnidoc    omnidocbench_en                         (v1.6, the 755 English pages; installs its CDM toolchain in the job)
#   screens    screen_spot_v2 screen_spot_pro os_world_g
# olmo-eval: OE [/root/olmo-eval-wt-v8x], branch jasonr/v8-sft-eval-screens = rustins/v8-small-mm-sft-eval@8b69140e (the
# commit of the 24-crop suite) plus the two commits that add the screen tasks; the provider code is 8b69140e's. The
# checkout must be clean and pushed: the job installs its HEAD.
# Env: PRIORITY [urgent: the eval cluster's queue is all urgent work, and jobs sent at high did not start in 26 hours
#      (2026-12-31 to 2027-01-01); a run's own suite is submitted before these, so it still queues ahead], GPUS [8],
#      WORKSPACE [ai2/oe-olmo3p5-mt], BUDGET [ai2/oe-other], OPENAI_SECRET [jasonr_OPENAI_API_KEY],
#      CHARXIV_CACHE [v8-new-data/evals/cache/charxiv_judge].
# Idempotent per tag: a tag with a recorded rc=0 Beaker ID in OUT_FILE is skipped. Line format as the 24-crop launcher:
#   <MODEL_TAG> <tag> <experiment id> rc=<rc> log=<log>
set -uo pipefail
MODEL_TAG=${1:?model tag, e.g. v8-v5-3p0b}; MODEL_PATH=${2:?olmo-core-export dir}; OUT_FILE=${3:?jobs file}; DRY=${4:-}
MODEL_PATH=${MODEL_PATH%/}
OE=${OE:-/root/olmo-eval-wt-v8x}
PY=${OLMO_EVAL_PY:-/weka/oe-training-default/rustin/olmo-eval/.venv/bin/python}
TOK=/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170
OC_V8=35d273ae0a94d6046196f209076fd765dff70f57   # model code identical to the training commit 9772e6e51
PRIORITY=${PRIORITY:-urgent}; GPUS=${GPUS:-8}; WORKSPACE=${WORKSPACE:-ai2/oe-olmo3p5-mt}; BUDGET=${BUDGET:-ai2/oe-other}
OPENAI_SECRET=${OPENAI_SECRET:-jasonr_OPENAI_API_KEY}
TAGS=${TAGS:-charxiv mathvista omnidoc screens}
DOWNLOADS=/weka/oe-training-default/jasonr/olmo-eval-downloads   # OSWorld-G's pinned files, so the job needs no GitHub
CHARXIV_CACHE=${CHARXIV_CACHE:-/weka/oe-training-default/jasonr/v8-new-data/evals/cache/charxiv_judge}   # one file per graded prompt

export OLMO_EVAL_EXTRA_WEKA_BUCKETS=olmo-3p5-post-checkpoints
export PYTHONDONTWRITEBYTECODE=1
LOG_DIR="$(dirname "$OUT_FILE")/vision_extras_launch"; mkdir -p "$LOG_DIR"
[[ -z $DRY ]] && touch "$OUT_FILE"

[[ -f "$MODEL_PATH/model.safetensors" ]] || { echo "Missing $MODEL_PATH/model.safetensors" >&2; exit 2; }
[[ -z $(GIT_OPTIONAL_LOCKS=0 git -C "$OE" status --porcelain --untracked-files=no) ]] || { echo "olmo-eval checkout $OE is dirty" >&2; exit 2; }
HEAD_SHA=$(GIT_OPTIONAL_LOCKS=0 git -C "$OE" rev-parse HEAD)
BRANCH=$(GIT_OPTIONAL_LOCKS=0 git -C "$OE" rev-parse --abbrev-ref HEAD)
REMOTE_SHA=$(GIT_OPTIONAL_LOCKS=0 git -C "$OE" ls-remote origin "refs/heads/$BRANCH" | cut -f1)
[[ "$HEAD_SHA" == "$REMOTE_SHA" ]] || { echo "olmo-eval HEAD $HEAD_SHA is not the pushed head of $BRANCH ($REMOTE_SHA)" >&2; exit 2; }

failures=0
launch_one() {
  local tag="$1" tasks="$2"
  if [[ -z $DRY ]] && grep -Eq "^${MODEL_TAG} ${tag} 01[A-Z0-9]{24} rc=0 " "$OUT_FILE" 2>/dev/null; then
    echo "SKIP ${MODEL_TAG} ${tag} (already recorded in $OUT_FILE)"; return 0
  fi
  local args=()
  for t in $tasks; do
    args+=(-t "$t")
    [[ "$tag" == charxiv* ]] && args+=(-o max_tokens=16384 -o temperature=0.6 -o top_p=0.95)   # per task, as the suite's cot_* tags
  done
  local prov=(
    -o provider.kind=olmo_core_vlm
    -o "provider.num_instances=$GPUS"
    -o provider.batch_size=32
    -o batching.chunk_size=32
    -o provider.kwargs.max_crops=24
    -o provider.kwargs.prompt_format=olmo35
    -o "provider.tokenizer=$TOK"
    -o provider.kwargs.thinking=generate
    -o "provider.package=https://github.com/allenai/OLMo-core.git@$OC_V8"
    -o 'provider.dependencies=["flash-linear-attention==0.5.2"]'
  )
  local sec=()
  [[ "$tag" == charxiv* ]] && sec=(--secret-env "$OPENAI_SECRET:OPENAI_API_KEY" --env "CHARXIV_GPT_CACHE_DIR=$CHARXIV_CACHE")
  local grp=(-g "olmo35-mmsft-${MODEL_TAG}-c24-extras") mode=(--yes)
  local exp_name="jasonr-sft-c24-extras-${MODEL_TAG}-${tag}"
  local log="$LOG_DIR/${MODEL_TAG}_${tag}_$(date +%Y%m%d_%H%M%S).log"
  if [[ -n $DRY ]]; then grp=(); mode=(--dry-run --yes); log="$LOG_DIR/dryrun_${MODEL_TAG}_${tag}.log"; fi
  (cd "$OE" && PYTHONPATH="$OE/src" "$PY" -c "from olmo_eval.cli import main; main()" \
    beaker launch -n "$exp_name" -m "$MODEL_PATH" "${args[@]}" \
    --harness default "${prov[@]}" \
    -c ai2/holmes --gpus "$GPUS" -p "$PRIORITY" --min-runtime 8h -T 24h \
    -w "$WORKSPACE" -B "$BUDGET" "${grp[@]}" \
    --env OLMO_EVAL_PROVIDER_INIT_TIMEOUT=3600 --env OMP_NUM_THREADS=4 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env "OLMO_EVAL_DOWNLOAD_CACHE=$DOWNLOADS" \
    "${sec[@]}" --no-save-requests --no-follow "${mode[@]}") > "$log" 2>&1
  local rc=$?
  if [[ -n $DRY ]]; then
    echo "DRYRUN ${MODEL_TAG} ${tag} rc=${rc} log=${log}"; [[ $rc -ne 0 ]] && failures=$((failures + 1)); return 0
  fi
  local eid
  eid=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'beaker\.org/ex/01[A-Z0-9]{24}' | tail -1 | awk -F/ '{print $NF}')
  echo "${MODEL_TAG} ${tag} ${eid:-NONE} rc=${rc} log=${log}" | tee -a "$OUT_FILE"
  [[ "$rc" -ne 0 || -z "$eid" ]] && failures=$((failures + 1))
}

for spec in \
  "charxiv|charxiv_reasoning" \
  "charxiv_desc|charxiv_descriptive" \
  "mathvista|math_vista:offline" \
  "omnidoc|omnidocbench_en" \
  "screens|screen_spot_v2 screen_spot_pro os_world_g"; do
  IFS='|' read -r tag tasks <<< "$spec"
  [[ " $TAGS " == *" $tag "* ]] || continue
  launch_one "$tag" "$tasks"
done
if [[ "$failures" -gt 0 ]]; then echo "EXTRAS-LAUNCH-INCOMPLETE failures=${failures}" >&2; exit 1; fi
[[ -n $DRY ]] && echo "EXTRAS-DRYRUN-OK" || echo "EXTRAS-LAUNCHED"
