#!/bin/bash
# Runs inside lmsysorg/sglang:qwen4 (pinned by digest). make_job.py inlines the two phase scripts below
# (the open-instruct branch is not mounted in the job). Every cache this job writes is job-local under
# /tmp/q4, except the model weights, which go to HF_HUB_CACHE as ordinary model-download caching.
#   RUN_LABEL           label of this job's SGLang configuration (phase A writes /results/$RUN_LABEL)
#   SGLANG_EXTRA_FLAGS  extra server flags for that configuration
#   RUN_LABEL=none      skip phase A (score PREV_RUNS only)
#   PREV_RUNS           optional "label=dir ..." of earlier phase A outputs (mounted read-only) to score too
set -uo pipefail
mkdir -p /results /tmp/q4
export HF_HOME=/tmp/q4/hfhome HF_MODULES_CACHE=/tmp/q4/hf_modules PIP_CACHE_DIR=/tmp/q4/pipcache \
  UV_CACHE_DIR=/tmp/q4/uvcache PIP_DISABLE_PIP_VERSION_CHECK=1
RUN_LABEL=${RUN_LABEL:-default}
echo "[job] start $(date -u +%FT%TZ) host=$(hostname) label=$RUN_LABEL extra='${SGLANG_EXTRA_FLAGS:-}' prev='${PREV_RUNS:-}'"
nvidia-smi
python3 -c "import sys; print('[job] python', sys.executable, sys.version)"
cat > /tmp/q4/phase_a.py <<'PYEOF_A'
__PHASE_A__
PYEOF_A
cat > /tmp/q4/phase_b.py <<'PYEOF_B'
__PHASE_B__
PYEOF_B
cd /tmp/q4
RUNS="${PREV_RUNS:-}"
ra=0
if [ "$RUN_LABEL" != none ]; then
  mkdir -p "/results/$RUN_LABEL"
  RESULTS_DIR="/results/$RUN_LABEL" python3 /tmp/q4/phase_a.py 2>&1 | tee "/results/$RUN_LABEL/phase_a.log"
  ra=${PIPESTATUS[0]}
  echo "[job] phase A exit $ra $(date -u +%FT%TZ)"
  if [ "$ra" = 0 ]; then RUNS="$RUNS $RUN_LABEL=/results/$RUN_LABEL"; fi
fi
if [ -z "${RUNS// /}" ]; then exit "$ra"; fi

# Job-local Transformers 5.26 for the reference forward. The image's python3 is the /opt/sglang venv;
# install into a separate --target dir and put it first on PYTHONPATH for phase B only.
python3 -m pip install --no-cache-dir --target /tmp/q4/tfsite "transformers==5.26.0" 2>&1 | tail -15
export_tf="PYTHONPATH=/tmp/q4/tfsite"
env $export_tf python3 -c "import torch, transformers; print('[job] phase B torch', torch.__version__, 'transformers', transformers.__version__, transformers.__file__)"
python3 -c "import torch, transformers; print('[job] server env unchanged: torch', torch.__version__, 'transformers', transformers.__version__)"
# USE_HUB_KERNELS=NO: plain PyTorch reference (transformers 5.26 would otherwise fetch Hub kernels).
# shellcheck disable=SC2086
env $export_tf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO RESULTS_DIR=/results python3 /tmp/q4/phase_b.py $RUNS 2>&1 | tee /results/phase_b.log
rb=${PIPESTATUS[0]}
echo "[job] phase B exit $rb $(date -u +%FT%TZ)"
exit "$rb"
