#!/bin/bash
# CPU venv for the Small multimodal export: MaxText's requirements at the hero's commit (minus libtpu; jax CPU), CPU
# torch 2.13, OLMo-core #942 and MaxText as editable checkouts, fla 0.5.2 (OLMo-core's KDA needs it to build the model).
#   build_venv.sh VENV_DIR MAXTEXT_CHECKOUT OLMO_CORE_CHECKOUT MT_REQS
# MT_REQS = MaxText's src/dependencies/requirements/generated_requirements/tpu-requirements.txt without libtpu, sympy,
# mpmath (torch 2.13 needs a newer sympy). Env: UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR (uv-managed CPython, so the venv
# runs on a machine without this box's Python). export_job.sh builds it on the node's local disk (Weka writes of
# torch's many small files crawl).
set -euxo pipefail
V=$1; MT=$2; OC=$3; REQS=$4
command -v uv >/dev/null || pip install -q uv
export UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed
uv python install 3.12
uv venv -q --allow-existing --python 3.12 "$V"
PY=$V/bin/python
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cpu 'torch>=2.13,<2.14' torchvision
uv pip install --python "$PY" -r "$REQS" 'jax[cpu]' 'torch>=2.13,<2.14' --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$PY" 'cached-path>=1.7.2' 'dataclass-extensions>=0.3.0' bettermap pandas safetensors \
  importlib_resources pypdfium2 gcsfs
uv pip install --python "$PY" "flash-linear-attention==0.5.2" "triton==3.7.0" "huggingface-hub==2.5.0"
uv pip install --python "$PY" --no-deps -e "$OC"
uv pip install --python "$PY" --no-deps -e "$MT"
"$PY" -c "import jax, torch, olmo_core, maxtext, tensorstore, fla.ops.kda; print('VENV-OK', jax.__version__, torch.__version__)"
