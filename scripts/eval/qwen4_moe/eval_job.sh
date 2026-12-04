# Job body for the Qwen4 HTTP eval path (make_eval_job.py inlines the two Python files).
# The image's own SGLang serves the model; olmo-eval runs from a separate venv as an HTTP
# client only. Nothing is installed into /opt/sglang.
set -uo pipefail
mkdir -p /results /tmp/q4
export PIP_CACHE_DIR=/tmp/q4/pipcache UV_CACHE_DIR=/tmp/q4/uvcache PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/tmp/q4/hfhome HF_MODULES_CACHE=/tmp/q4/hf_modules
SGL_PY=$(command -v python3)
OE_REF=${OE_REF:-42ec92aace54cc988145fcc2b68fda742f7e5421}
log() { echo "[job $(date -u +%H:%M:%S)] $*"; }
# GET a local URL with the image's python (curl may be missing); prints the body, fails on error.
hget() { "$SGL_PY" -c "import sys, urllib.request; sys.stdout.write(urllib.request.urlopen(sys.argv[1], timeout=10).read().decode())" "$1"; }

cat > /tmp/q4/probe_http.py <<'__EOF_PROBE__'
__PROBE__
__EOF_PROBE__
cat > /tmp/q4/summarize_eval.py <<'__EOF_SUM__'
__SUMMARIZE__
__EOF_SUM__

log "sglang python: $SGL_PY"
"$SGL_PY" -c "import sglang, torch, transformers; print('sglang', sglang.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)" | tee /results/env_versions.txt
"$SGL_PY" -m pip freeze > /results/sglang_env_before.txt 2>/dev/null

# ---- model snapshot (shared HF model cache, read-mostly) ----
SNAP=$(HF_HUB_CACHE=$HF_HUB_CACHE "$SGL_PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen4-35B-A3B', revision='$QWEN4_REV'))")
log "snapshot: $SNAP"

# ---- server ----
FLAGS="--trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4 --tp-size 1 --dtype bfloat16 \
--context-length 262144 --mem-fraction-static 0.8 --max-running-requests 256 --chunked-prefill-size 8192 \
--disable-radix-cache --host 127.0.0.1 --port 30000 --served-model-name Qwen/Qwen4-35B-A3B --log-level info \
--cuda-graph-backend-prefill disabled --disable-flashinfer-autotune --moe-runner-backend triton \
--kv-cache-dtype bfloat16 ${SGLANG_EXTRA_FLAGS:-}"
echo "$SGL_PY -m sglang.launch_server --model-path $SNAP $FLAGS" > /results/server_cmd.txt
T_SERVER=$(date +%s)
"$SGL_PY" -m sglang.launch_server --model-path "$SNAP" $FLAGS > /results/server.log 2>&1 &
SERVER_PID=$!

# ---- olmo-eval client venv (separate interpreter tree, no sglang extra), built while the server loads ----
(
  set -e
  command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git >/dev/null)
  # uv goes into its own --target dir (not the server env); the venv is built from the base interpreter.
  "$SGL_PY" -m pip install -q --no-cache-dir --target /tmp/q4/uvtool uv
  UV="env PYTHONPATH=/tmp/q4/uvtool $SGL_PY -m uv"
  $UV venv -q --python "$SGL_PY" /tmp/q4/oevenv
  $UV pip install -q --python /tmp/q4/oevenv/bin/python \
    "olmo-eval[clients] @ git+https://github.com/allenai/olmo-eval-internal.git@${OE_REF}"
  $UV pip freeze --python /tmp/q4/oevenv/bin/python > /results/oevenv_freeze.txt
) > /results/oevenv_install.log 2>&1
OE_INSTALL_RC=$?
log "olmo-eval install rc=$OE_INSTALL_RC (log: oevenv_install.log)"
if [ $OE_INSTALL_RC -ne 0 ]; then tail -30 /results/oevenv_install.log; kill $SERVER_PID; exit 3; fi
/tmp/q4/oevenv/bin/python -c "import sys; print(sys.prefix, sys.version)"
/tmp/q4/oevenv/bin/python -c "import torch" 2>/dev/null && log "WARNING: torch importable in the client venv" || log "client venv has no torch (expected)"

# ---- wait for the server ----
for i in $(seq 1 240); do
  if hget http://127.0.0.1:30000/health_generate >/dev/null 2>&1; then break; fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then log "server exited"; tail -50 /results/server.log; exit 4; fi
  sleep 10
done
hget http://127.0.0.1:30000/health_generate >/dev/null 2>&1 || { log "server not healthy"; tail -50 /results/server.log; kill $SERVER_PID; exit 5; }
log "server ready after $(( $(date +%s) - T_SERVER )) s"
hget http://127.0.0.1:30000/v1/models > /results/v1_models.json
grep -m3 -i "default chat sampling params\|KV Cache is allocated\|max_total_num_tokens" /results/server.log

# ---- direct HTTP probe: content/reasoning split, token ids, truncation ----
/tmp/q4/oevenv/bin/python /tmp/q4/probe_http.py /results/probe.json 2>&1 | tee /results/probe.log

# ---- olmo-eval over HTTP ----
cd /tmp/q4
T0=$(date +%s)
env HF_HOME=/tmp/q4/oe_hf HF_HUB_CACHE=/tmp/q4/oe_hf/hub OLMO_EVAL_UPLOAD=0 \
  /tmp/q4/oevenv/bin/olmo-eval run --no-upload -m Qwen/Qwen4-35B-A3B -O /results/oe \
  --harness default \
  -o provider.kind=vllm_server -o provider.base_url=http://127.0.0.1:30000/v1 \
  -o provider.max_concurrency=${OE_MAX_CONCURRENCY:-64} \
  $OE_TASK_ARGS 2>&1 | tee /results/olmo_eval.log
OE_RC=${PIPESTATUS[0]}
T1=$(date +%s)
log "olmo-eval rc=$OE_RC wall=$((T1 - T0)) s"
echo "{\"olmo_eval_rc\": $OE_RC, \"olmo_eval_wall_s\": $((T1 - T0)), \"server_start_to_eval_end_s\": $((T1 - T_SERVER))}" > /results/timing.json

/tmp/q4/oevenv/bin/python /tmp/q4/summarize_eval.py /results/oe /results/eval_summary.json 2>&1 | tee /results/eval_summary.log

grep -c "Decode batch" /results/server.log | xargs -I{} echo "decode log lines: {}"
"$SGL_PY" -m pip freeze > /results/sglang_env_after.txt 2>/dev/null
cmp -s /results/sglang_env_before.txt /results/sglang_env_after.txt && log "server env unchanged" || log "WARNING: server env changed"
kill $SERVER_PID; wait $SERVER_PID 2>/dev/null
exit $OE_RC
