#!/bin/bash
# Runs inside lmsysorg/sglang:qwen4 (pinned by digest). make_job.py inlines the two phase scripts below
# (the open-instruct branch is not mounted in the job). Every cache this job writes is job-local under
# /tmp/q4, except the model weights, which go to HF_HUB_CACHE as ordinary model-download caching.
set -uo pipefail
mkdir -p /results /tmp/q4
export HF_HOME=/tmp/q4/hfhome HF_MODULES_CACHE=/tmp/q4/hf_modules PIP_CACHE_DIR=/tmp/q4/pipcache \
  UV_CACHE_DIR=/tmp/q4/uvcache PIP_DISABLE_PIP_VERSION_CHECK=1 RESULTS_DIR=/results
echo "[job] start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi
python3 -c "import sys; print('[job] python', sys.version)"
cat > /tmp/q4/phase_a.py <<'PYEOF_A'
__PHASE_A__
PYEOF_A
cat > /tmp/q4/phase_b.py <<'PYEOF_B'
__PHASE_B__
PYEOF_B
cd /tmp/q4
python3 /tmp/q4/phase_a.py 2>&1 | tee /results/phase_a.log
ra=${PIPESTATUS[0]}
echo "[job] phase A exit $ra $(date -u +%FT%TZ)"
if [ "$ra" != 0 ]; then exit "$ra"; fi

# Job-local Transformers 5.26 for the reference forward; the server's environment is not touched.
PYB=""
if python3 -m venv --system-site-packages /tmp/q4/hfvenv >/tmp/q4/venv.log 2>&1; then
  /tmp/q4/hfvenv/bin/python -m pip install --no-cache-dir "transformers==5.26.0" 2>&1 | tail -25
  PYB=/tmp/q4/hfvenv/bin/python
elif command -v uv >/dev/null 2>&1; then
  cat /tmp/q4/venv.log
  uv venv --system-site-packages -p "$(command -v python3)" /tmp/q4/hfvenv && \
    VIRTUAL_ENV=/tmp/q4/hfvenv uv pip install "transformers==5.26.0" 2>&1 | tail -25
  PYB=/tmp/q4/hfvenv/bin/python
else
  cat /tmp/q4/venv.log
  python3 -m pip install --no-cache-dir --target /tmp/q4/tfsite "transformers==5.26.0" 2>&1 | tail -25
  PYB="env PYTHONPATH=/tmp/q4/tfsite python3"
fi
$PYB -c "import torch, transformers; print('[job] phase B torch', torch.__version__, 'transformers', transformers.__version__)"
python3 -c "import torch, transformers; print('[job] server env still torch', torch.__version__, 'transformers', transformers.__version__)"
HF_HUB_OFFLINE=1 $PYB /tmp/q4/phase_b.py 2>&1 | tee /results/phase_b.log
rb=${PIPESTATUS[0]}
echo "[job] phase B exit $rb $(date -u +%FT%TZ)"
exit "$rb"
