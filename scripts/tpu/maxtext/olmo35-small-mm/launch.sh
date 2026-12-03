#!/bin/bash
# Launch export_job.sh on Beaker for one staged checkpoint (see README.md). Prints the experiment id.
#   launch.sh NAME ITEMS DCP_OUT BATCH_DIR WORK_DIR [STAGES]
# Env: OI (this checkout's scripts as jobs see them, on Weka) [/weka/oe-training-default/jasonr/c18mm/oi],
#      CPU_PY, MAXTEXT_SRC, OLMO_CORE_DIR, OLMO_EVAL_DIR, OLMO_CONFIG (defaults: the C18 session's), IMAGE, CLUSTER,
#      WORKSPACE, BUDGET, PRIORITY, DRY_RUN=1 (print the spec only).
set -euo pipefail
NAME=$1; ITEMS=$2; DCP=$3; BATCH=$4; WORK=$5; STAGES=${6:-convert verify mtce occe export sanity}
HERE=$(cd "$(dirname "$0")" && pwd)
B=/weka/oe-training-default/jasonr/c18mm
OI=${OI:-$B/oi}
spec=$(mktemp --suffix .yaml)
sed -e "s#@DESC@#${DESC:-$NAME: MaxText Small mm -> OLMo-core DCP + verification}#" -e "s#@NAME@#$NAME#" \
  -e "s#@IMAGE@#${IMAGE:-01M28XX5N4KM6PD0G81KC41BDW}#" \
  -e "s#@OI@#$OI#" -e "s#@ITEMS@#$ITEMS#" -e "s#@DCP@#$DCP#" -e "s#@BATCH@#$BATCH#" -e "s#@WORK@#$WORK#" \
  -e "s#@STAGES@#$STAGES#" -e "s#@OCCE_MODES@#${OCCE_MODES:-fp32 bf16 bf16_router_fp32}#" -e "s#@MT_REQS@#${MT_REQS:-$B/mt-reqs.txt}#" \
  -e "s#@MAXTEXT_SRC@#${MAXTEXT_SRC:-$B/maxtext-8425c22cb/src}#" \
  -e "s#@OLMO_CORE_DIR@#${OLMO_CORE_DIR:-/weka/oe-training-default/jasonr/home/OLMo-core-mmsft-7074cf4}#" \
  -e "s#@OLMO_EVAL_DIR@#${OLMO_EVAL_DIR:-/weka/oe-training-default/jasonr/home/olmo-eval-wt-mmsft}#" \
  -e "s#@OLMO_CONFIG@#${OLMO_CONFIG:-$B/small_mm_config.json}#" -e "s#@PRIORITY@#${PRIORITY:-urgent}#" \
  -e "s#@CLUSTER@#${CLUSTER:-ai2/holmes, ai2/jupiter}#" "$HERE/beaker_export.yaml.tmpl" > "$spec"
if [[ -n ${DRY_RUN:-} ]]; then cat "$spec"; exit 0; fi
beaker experiment create "$spec" --workspace "${WORKSPACE:-ai2/olmo-instruct}" --name "$NAME"
