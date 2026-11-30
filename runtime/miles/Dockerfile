# syntax=docker/dockerfile:1
# Binary dependencies, including FA2/FA3/FA4, are already in the locked base.
ARG BASE_IMAGE=open-instruct-miles-binary-base:20261027
FROM ${BASE_IMAGE} AS runtime-base
COPY runtime/miles/runtime.lock.json /opt/core-rl/build/runtime/miles/runtime.lock.json
COPY scripts/miles/prepare_runtime.py /opt/core-rl/build/scripts/miles/prepare_runtime.py
RUN python /opt/core-rl/build/scripts/miles/prepare_runtime.py /opt/core-rl/sources
COPY runtime/miles/runtime.lock.json /opt/core-rl/runtime/miles/runtime.lock.json
# Install metadata/entrypoints; the existing source overlay does not load optional Rust extensions.
# Keep isolated-build downloads out of the runtime image.
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    SGLANG_BUILD_RUST_EXTS=none UV_LINK_MODE=copy uv pip install --system --no-deps \
    -e /opt/core-rl/sources/olmo-core -e /opt/core-rl/sources/miles \
    -e /opt/core-rl/sources/olmo-sglang -e /opt/core-rl/sources/sglang/python \
    -e /opt/core-rl/sources/megatron-lm -e /opt/core-rl/sources/megatron-bridge
# The native OPD launcher explicitly prepends this historical Megatron location.
RUN mkdir -p /src && ln -sT /opt/core-rl/sources/megatron-lm /src/Megatron-LM

FROM runtime-base AS application
# Pure-Python verifier updates must also reach builds using the pinned binary base.
COPY runtime/miles/verifier-requirements.txt /opt/core-rl/runtime/miles/verifier-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    UV_LINK_MODE=copy uv pip install --system --no-deps -r /opt/core-rl/runtime/miles/verifier-requirements.txt
# Task-grader libraries reach application builds reusing the pinned binary base.
COPY runtime/miles/task-verifier-requirements.txt /opt/core-rl/runtime/miles/task-verifier-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    UV_LINK_MODE=copy uv pip install --system --no-deps -r /opt/core-rl/runtime/miles/task-verifier-requirements.txt
ARG SOURCE_REVISION
LABEL org.opencontainers.image.revision=${SOURCE_REVISION}
RUN printf '%s\n' "$SOURCE_REVISION" > /opt/core-rl/source-revision
COPY open_instruct /opt/core-rl/open_instruct
COPY tests/miles /opt/core-rl/tests/miles
COPY scripts/miles /opt/core-rl/scripts/miles
COPY runtime/miles/Dockerfile /opt/core-rl/runtime/miles/Dockerfile
COPY runtime/miles/router_shim /opt/core-rl/runtime/miles/router_shim
# sgl-router sets TCP_USER_TIMEOUT=30s upstream, which aborts healthy long /generate calls after one lost
# keepalive probe. The .pth hook re-execs only `python -m sglang_router.launch_router` with this shim
# preloaded (docs/miles/operations.md). The checks below prove the shim drops the option and the hook loads.
RUN mkdir -p /opt/core-rl/lib \
    && cc -shared -fPIC -O2 -Wall -Werror -o /opt/core-rl/lib/no_tcp_user_timeout.so \
       /opt/core-rl/runtime/miles/router_shim/no_tcp_user_timeout.c -ldl -pthread \
    && SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && cp /opt/core-rl/runtime/miles/router_shim/oi_router_preload.py /opt/core-rl/runtime/miles/router_shim/oi_router_preload.pth "$SITE/" \
    && LD_PRELOAD=/opt/core-rl/lib/no_tcp_user_timeout.so python -c "import socket; s = socket.socket(); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, 30000); assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 0" \
    && python -c "import sys; assert 'oi_router_preload' in sys.modules, 'router shim .pth hook not loaded'"
COPY configs/miles /opt/core-rl/configs/miles
COPY docs/miles /opt/core-rl/docs/miles
COPY README.md /opt/core-rl/README.md
# sglang-router re-serializes /generate bodies without the flat top-logprob flags;
# this makes native /generate return candidates as flat base64 arrays anyway.
ENV SGLANG_DEFAULT_FLAT_OUTPUT_TOP_LOGPROBS_B64=1
ENV PYTHONPATH=/opt/core-rl/sources/sglang/python:/opt/core-rl/sources/olmo-sglang/src:/opt/core-rl:/opt/core-rl/sources/olmo-core/src:/opt/core-rl/sources/miles:/opt/core-rl/sources/megatron-lm:/opt/core-rl/sources/megatron-bridge/src
WORKDIR /opt/core-rl
RUN python -m compileall -q /opt/core-rl/open_instruct/miles /opt/core-rl/sources/olmo-core/src/olmo_core /opt/core-rl/sources/miles/miles
RUN python -c "from open_instruct.miles.configuration.config import RunConfig"
RUN python scripts/miles/check_verifier_dependencies.py

RUN python -c "from open_instruct.miles.rewards.verifiers import GSM8KVerifier; v = GSM8KVerifier(); assert v([], 'The answer is 42', '42').score == 1; assert v([], 'The answer is 43', '42').score == 0"

# Exercise the same isolated parser/ANTLR path used by rollout workers.
RUN python -c "import asyncio; from open_instruct.miles.rewards.math_verifier import MathVerifier; v = MathVerifier(); assert asyncio.run(v.async_call([], r'\\boxed{-2}', '-2, 3')).score == 0; assert asyncio.run(v.async_call([], r'\\boxed{3, -2}', '-2, 3')).score == 1"

RUN python -c "import olmo_sglang; assert olmo_sglang.__file__.startswith('/opt/core-rl/sources/olmo-sglang/src/'); from olmo_sglang.attention import PerHeadRMSNorm"

RUN python -c "import sglang; import sglang.srt.server_args; import sglang.srt.entrypoints.engine; from importlib.metadata import version; assert sglang.__file__.startswith('/opt/core-rl/sources/sglang/python/'); assert version('sglang-kernel') == '0.4.7'"
