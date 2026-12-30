#!/bin/bash
# rejudge_caption.sh LABEL CAPTION_EXPERIMENT_ID [--dry-run]
#
# The caption judge inside the eval calls gpt-4o-2024-05-13, which OpenAI retired on 2026-10-23: every dense_caption
# job since then scores 0 (each caption carries a 404 "deprecated" scoring error). This re-judges the captions a
# finished job saved, with gpt-4o-2024-08-06, exactly as Rustin did for the H318 arms: his script
# (rustin/mt-lr/judge_probe/rejudge.py; scripts/rejudge.py is a copy, sha256 checked below) and his job spec, with
# our paths. Output: evals/caption_rejudge/LABEL/out/LABEL.json (recall, consistency, avg) and LABEL.captions.jsonl
# (per caption, with native_id), which pair_margins.py reads with --captions.
# --dry-run: fetch the captions and write the spec; submit nothing.
set -euo pipefail
LABEL=${1:?label, e.g. h319-v5-vlr}; EID=${2:?experiment id of the finished caption job}; DRY=${3:-}
ROOT=/weka/oe-training-default/jasonr/v8-new-data; R=$ROOT/evals/caption_rejudge; W=$R/$LABEL
SCRIPT=$ROOT/scripts/rejudge.py; SHA=339981822c140e24
[[ $(sha256sum $SCRIPT | cut -c1-16) == $SHA ]] || { echo "scripts/rejudge.py is not the pinned copy" >&2; exit 2; }
[[ -f $W/SUBMITTED && -z $DRY ]] && { echo "already submitted: $(cat $W/SUBMITTED)"; exit 0; }
st=$(beaker experiment get "$EID" --format json | python3 -I -c "
import json,sys; d=json.load(sys.stdin); j=(d[0] if isinstance(d,list) else d)['jobs'][-1]; s=j['status']
print('%s %s' % (s.get('exitCode') if s.get('finalized') else 'running', (j.get('result') or {}).get('beaker') or j.get('execution',{}).get('result',{}).get('beaker')))")
read -r code ds <<< "$st"
[[ $code == 0 ]] || { echo "caption job $EID has not finished with exit 0 (state: $code)" >&2; exit 3; }
mkdir -p $W/$LABEL $W/out $W/fetch $R/cache
P=$W/$LABEL/dense_caption_predictions.jsonl     # the per-caption output is named after this file's folder
if [[ ! -s $P ]]; then
  beaker dataset fetch "$ds" --prefix predictions --output $W/fetch > /dev/null
  src=$(find $W/fetch -name 'dense_caption_*-predictions.jsonl' | head -1)
  [[ -n $src ]] || { echo "no dense_caption predictions in dataset $ds" >&2; exit 4; }
  cp "$src" $P
fi
n=$(wc -l < $P); [[ $n == 2730 ]] || { echo "expected 2730 captions, found $n" >&2; exit 5; }
cat > $W/rejudge_spec.yaml <<YAML
version: v2
description: Offline gpt-4o-2024-08-06 re-judge of $LABEL dense_caption predictions (2,730 images); copy of rustin/mmsft/runs/v8-v5-3p0b/work/caption_rejudge/rejudge_spec.yaml, paths only
tasks:
  - name: $LABEL-rejudge-caption
    image:
      docker: ghcr.io/astral-sh/uv:python3.12-bookworm
    command: [/bin/bash, -c]
    arguments:
      - |
        set -euo pipefail
        uv venv -q -p 3.12 /tmp/venv
        uv pip install -q --python /tmp/venv/bin/python openai numpy pyyaml rich click attrs httpx filelock tqdm sympy zstandard huggingface_hub pygments brotli
        export REJUDGE_CACHE=$R/cache
        mkdir -p "\$REJUDGE_CACHE" $W/out
        /tmp/venv/bin/python $SCRIPT \\
          gpt-4o-2024-08-06 \\
          $W/out \\
          $LABEL=$P
    envVars:
      - name: OPENAI_API_KEY
        secret: jasonr_OPENAI_API_KEY
    datasets:
      - mountPath: /weka/oe-training-default
        source:
          weka: oe-training-default
    result:
      path: ""
    resources:
      cpuCount: 8
      memory: 16 GiB
    context:
      priority: high
      minRuntime: 30m0s
      autoResume: true
    constraints:
      cluster:
        - ai2/holmes
        - ai2/saturn
        - ai2/rhea
    hostNetworking: false
    propagateFailure: false
    propagatePreemption: false
    timeout: 1h0m0s
budget: ai2/oe-other
YAML
echo "olmo-eval checkout the judge is imported from: $(GIT_OPTIONAL_LOCKS=0 git -C /weka/oe-training-default/rustin/olmo-eval rev-parse HEAD 2>/dev/null)" > $W/PROVENANCE
[[ -n $DRY ]] && { echo "DRY-RUN OK: $n captions at $P; spec $W/rejudge_spec.yaml"; exit 0; }
o=$(beaker experiment create $W/rejudge_spec.yaml --workspace ai2/oe-olmo3p5-mt --name "$LABEL-rejudge-caption" 2>&1)
id=$(grep -oE "01[A-Z0-9]{24}" <<< "$o" | head -1)
[[ -n $id ]] || { echo "submit failed: $(echo $o | cut -c1-300)" >&2; exit 6; }
echo "$(date -u +%FT%TZ) $LABEL $id caption_job=$EID" | tee $W/SUBMITTED
