#!/bin/bash
# Build the Olmo 3.5 multimodal SFT image with Cloud Build: MaxText at a pinned commit of jason718/maxtext, built with
# MaxText's own TPU dependencies Dockerfile (as olmo-gcp-infra's examples/olmo3-maxtext/cloudbuild.yaml builds
# us-docker.pkg.dev/ai2-olmo/olmo/maxtext:<commit>), then ./Dockerfile on top (CPU torch + OLMo-core for the olmo_mm
# loader). The tag is <maxtext commit>-olmocore-<first 9 of the OLMo-core commit>, the scheme of the reference run's
# image. As in ../image/build.sh, the Dockerfile travels inside the build config as a base64 tarball (no source
# upload), in steps of < 10,000 characters (Cloud Build's per-argument limit).
#   ./build.sh [run|e4|gates|small]   (default run; maxtext_source pins each)
#     run   217c8458: the reference run's image (jasonr-olmo35-mmsft-perf)
#     e4    ed83783e: the faster E4 flags (jasonr-olmo35-mmsft-perf2)
#     gates e3543ef2: perf2 + olmo_mm_batch_hash_steps, for ../k8s/olmo35-mm-sft-4x4x8-gate (jasonr-olmo35-mmsft-gates)
#     small e162d68a: gates + Small mm SFT config + prepacked text / image rows + keep_sources + producer loader, for
#           ../k8s/olmo35-small-mm-sft-* (jasonr-small-mm-sft); OLMo-core 7074cf40 (#942 head + #964, same loader as fd9bba1ba)
#     small-v4 2ad97d55: jasonr-small-mm-sft (674bb4e2, C18's hero code merged) + make_small_mm_image_config.py
#           --mixture v4 (jasonr-small-mm-sft-v4); OLMo-core f94a7872 (jasonr/olmo35-mmsft-v4: stage-2 v4 loaders, data_root,
#           pointing high-res, measured means), for the H306 v4 image-mix gate (ledger experiments/h306)
#     small-v4-bidir 83ac1850: small-v4 + bidirectional attention within image spans (olmo_bidirectional_image_attention,
#           default off; jasonr-small-mm-sft-v4-bidir); OLMo-core f94a7872 as small-v4; for H308 (ledger experiments/h308)
#     small-v4-hires 2ad97d55: small-v4's MaxText; OLMo-core 4bdc7902 (jasonr/mmsft-v4-hires: p_high_res on the OCR loaders,
#           the 'hires' variant), for H309 (ledger experiments/h309)
#     small-v4-hiresall 2ad97d55: small-v4's MaxText; OLMo-core 3623be9c (jasonr/mmsft-v4-hiresall: hires + p_high_res on the
#           caption, affordance and ER loaders, the 'hires_all' variant), for H310 (ledger experiments/h310)
#     small-v4-nemo 2ad97d55: small-v4's MaxText; OLMo-core ee8d4c5d (jasonr/mmsft-v4-nemo: hiresall + the 'ratio' and Nemotron
#           'n1' variants, NemotronVlDatasetConfig), for H313 (ledger experiments/h313)
#     small-v4-nemo2 2ad97d55: small-v4's MaxText; OLMo-core 99d88e1e (jasonr/mmsft-v4-nemo: + 'n4' reasoning and 'n3' grounding
#           variants), for H316 and H315
#     small-v4fix-nemo 2ad97d55: small-v4's MaxText; OLMo-core 28350fdb (jasonr/mmsft-v4-nemo merged with jasonr/mmsft-v4-sftprompt
#           64f44913: v4fix point prompts), for H313 N1, H315, H316 against H306's v4fix arm
#     small-v4fix-nemo-sg 2c8a2d71: small-v4fix-nemo + skip_guard_max_consecutive_spikes (default 2); OLMo-core 28350fdb, for
#           the H316 rerun (traces trip 2-consecutive spike halts)
# An existing tag is never rebuilt or overwritten: if the registry already has it, the script says so and exits 0. Only
# the -olmocore- tag is pushed; the MaxText base it builds on stays local to the build.
# BUILD_SERVICE_ACCOUNT optionally names the account to build as (a full projects/<project>/serviceAccounts/<email>
# resource; the reference images were built as image-builder@ai2-olmo.iam.gserviceaccount.com).
set -euo pipefail
cd "$(dirname "$0")"
LABEL=${1:-run}
read -r _ REPO MAXTEXT_REF OLMO_CORE_REF < <(awk -v l="$LABEL" '$1 == l' maxtext_source) || true
if [[ -z "${MAXTEXT_REF:-}" ]]; then
  echo "unknown image '$LABEL'; maxtext_source has: $(cut -d' ' -f1 maxtext_source | tr '\n' ' ')" >&2
  exit 2
fi
IMAGE=us-docker.pkg.dev/ai2-olmo/olmo/maxtext
TAG="${MAXTEXT_REF}-olmocore-${OLMO_CORE_REF:0:9}"
if gcloud artifacts docker images describe "$IMAGE:$TAG" --project=ai2-olmo >/dev/null 2>&1; then
  echo "$IMAGE:$TAG exists already; not rebuilding it"
  echo "IMAGE=$IMAGE:$TAG"
  exit 0
fi
CTX=$(tar czf - Dockerfile | base64 | tr -d '\n')
cfg=$(mktemp "${TMPDIR:-/tmp}/maxtext-build.XXXXXX")
trap 'rm -f -- "$cfg"' EXIT
{
  cat <<YAML
steps:
- name: gcr.io/cloud-builders/git
  args: [clone, --no-checkout, "$REPO", maxtext]
- name: gcr.io/cloud-builders/git
  dir: maxtext
  args: [checkout, "$MAXTEXT_REF"]
- name: gcr.io/cloud-builders/docker
  dir: maxtext
  env: [DOCKER_BUILDKIT=1]
  args: [build, --file=src/dependencies/dockerfiles/maxtext_tpu_dependencies.Dockerfile, --build-arg=MODE=stable,
    --build-arg=WORKFLOW=pre-training, --build-arg=DEVICE=tpu, --build-arg=JAX_VERSION=NONE,
    --build-arg=LIBTPU_VERSION=NONE, --build-arg=PACKAGE_DIR=src, --build-arg=TF=false,
    "--tag=$IMAGE:$MAXTEXT_REF", .]
YAML
  for ((i = 0; i < ${#CTX}; i += 9000)); do
    echo "- name: bash"
    echo "  args: [\"-c\", \"printf %s ${CTX:i:9000} >> ctx.b64\"]"
  done
  cat <<YAML
- name: bash
  args: ["-c", "mkdir overlay && base64 -d ctx.b64 | tar xzf - -C overlay && rm ctx.b64"]
- name: gcr.io/cloud-builders/docker
  dir: overlay
  env: [DOCKER_BUILDKIT=1]
  args: [build, "--build-arg=BASE=$IMAGE:$MAXTEXT_REF", "--build-arg=OLMO_CORE_REF=$OLMO_CORE_REF", "--tag=$IMAGE:$TAG", .]
images: ["$IMAGE:$TAG"]
YAML
  if [[ -n "${BUILD_SERVICE_ACCOUNT:-}" ]]; then
    printf 'serviceAccount: %s\n' "$BUILD_SERVICE_ACCOUNT"
  fi
  cat <<YAML
options:
  machineType: E2_HIGHCPU_32
  logging: CLOUD_LOGGING_ONLY
timeout: 7200s
YAML
} > "$cfg"
echo "building $IMAGE:$TAG from $REPO@$MAXTEXT_REF + allenai/OLMo-core@$OLMO_CORE_REF"
gcloud builds submit --project=ai2-olmo --no-source --config="$cfg"
echo "IMAGE=$IMAGE:$TAG"
