#!/bin/bash
# Exits with one line when something this plan waits on changes: H319's read (a comment on its run log, a change of its
# hypothesis file on main, or an open PR with H319 in the title), the seed run reaching a terminal state or restarting,
# or a baseline eval job finishing. Otherwise exits after MAX_HOURS with a "no change" line.
# WATCH="label=<experiment id> label=<jobs file> ..." adds Beaker jobs: an experiment id is reported when it finishes,
# a jobs file (lines "<model tag> <tag> <experiment id> ...") when every job in it has finished.
REPO=allenai/olmo-post-training-ledger
K="kubectl --context gke_ai2-olmo_us-central2-b_gke-tpu-v4 -n olmo"
JOBS=${JOBS:-/weka/oe-training-default/jasonr/v8-new-data/runs/baselines-v5/vision_extras_jobs.txt}   # each finished job of this file is reported; JOBS=/dev/null and a WATCH entry report the file once, when all are done
MAX_HOURS=${MAX_HOURS:-4}; SLEEP=${SLEEP:-600}
h319_file=$(timeout 60 gh api "repos/$REPO/contents/hypotheses?ref=main" --jq '.[] | select(.name|startswith("H319-")) | .name' 2>/dev/null)
sha0=$(timeout 60 gh api "repos/$REPO/contents/hypotheses/$h319_file?ref=main" --jq .sha 2>/dev/null)
prs0=$(timeout 60 gh pr list --repo $REPO --search "H319 in:title" --state open --json number --jq 'map(.number)|sort|join(",")' 2>/dev/null)
done0=${DONE0:-}
kstate=${KSTATE0:-ok}; kerr=$(mktemp); passes=0
# The seed run also logs every update to W&B (the user's own project; key from ~/.netrc, never printed). It is the
# only view of the run while the cluster is not readable, and the only stall check at any time.
WBQ='{"query":"query { project(name:\"olmo35-maxtext\", entityName:\"ai2-llm\") { run(name:\"h321-v5-vlr-8x8x8-s1\") { state summaryMetrics } } }"}'
wb() {  # -> "<state> <last step> <minutes since the last logged update>" or "unknown"
  timeout 60 curl -s --netrc -A run-status-check -H 'Content-Type: application/json' -d "$WBQ" https://api.wandb.ai/graphql 2>/dev/null | python3 -I -c '
import json, sys, time
try:
    r = json.load(sys.stdin)["data"]["project"]["run"]; s = json.loads(r.get("summaryMetrics") or "{}")
    print(r["state"], int(s["_step"]), int((time.time() - float(s["_timestamp"])) / 60))
except Exception:
    print("unknown")'
}
jstate() {  # experiment id -> queued | running | exit=<code> | canceled | unknown
  timeout 60 beaker experiment get "$1" --format json 2>/dev/null | python3 -I -c "
import json,sys
try:
    d=json.load(sys.stdin); e=d[0] if isinstance(d,list) else d; j=(e.get('jobs') or [{}])[-1].get('status',{})
    print('exit=%s' % j.get('exitCode') if j.get('exited') else ('canceled' if j.get('canceled') else ('running' if j.get('started') else 'queued')))
except Exception: print('unknown')"
}
STALL_MIN=${STALL_MIN:-40}
end=$(( $(date +%s) + MAX_HOURS * 3600 ))
while (( $(date +%s) < end )); do
  n=$(timeout 60 gh issue view 2115 --repo $REPO --json comments --jq '.comments|length' 2>/dev/null)
  [[ -n "$n" && "$n" -gt 0 ]] && { echo "CHANGE: H319 run log #2115 now has $n comment(s)"; exit 0; }
  sha=$(timeout 60 gh api "repos/$REPO/contents/hypotheses/$h319_file?ref=main" --jq .sha 2>/dev/null)
  [[ -n "$sha" && -n "$sha0" && "$sha" != "$sha0" ]] && { echo "CHANGE: H319's hypothesis file changed on main"; exit 0; }
  prs=$(timeout 60 gh pr list --repo $REPO --search "H319 in:title" --state open --json number --jq 'map(.number)|sort|join(",")' 2>/dev/null)
  [[ "$prs" != "$prs0" && -n "$prs" ]] && { echo "CHANGE: open ledger PRs with H319 in the title: $prs (was: ${prs0:-none})"; exit 0; }
  # Cluster checks. A kubectl that cannot answer (expired gcloud login, network) is not a change of the run:
  # it is reported once (unless KSTATE0=bad says it is already known) and the other checks go on.
  cond=$(timeout 60 $K get jobset olmo35-small-mm-sft-h321-vlr-s1 -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type} {end}' 2>"$kerr"); krc=$?
  if (( krc == 0 )); then
    pout=$(timeout 90 $K get pods -l jobset.sigs.k8s.io/jobset-name=olmo35-small-mm-sft-h321-vlr-s1 --no-headers 2>"$kerr"); krc=$?
  fi
  if (( krc != 0 )); then
    why=$(grep -oE 'Reauthentication failed|Unauthorized|timed out|i/o timeout|connection refused|no such host' "$kerr" | head -1)
    [[ "$kstate" == ok ]] && { echo "CHANGE: cluster not readable (kubectl rc=$krc ${why:-unknown reason}); seed run state unknown"; exit 0; }
    cond="?"; pods="(cluster not readable: ${why:-rc=$krc})"
  else
    pods=$(echo "$pout" | awk 'NF {c[$3]++; r+=$4} END {for (k in c) printf "%s=%d ", k, c[k]; printf "restarts=%d", r}')
    case "$cond" in *Completed*|*Failed*) echo "CHANGE: seed run JobSet is $cond"; exit 0;; esac
    if [[ "$pods" != *"Running=128"* || "$pods" != *"restarts=0"* ]]; then echo "CHANGE: seed run pods: $pods"; exit 0; fi
    [[ "$kstate" == bad ]] && { echo "CHANGE: cluster readable again; seed run pods: $pods"; exit 0; }
    kstate=ok
  fi
  read -r wst wstep wage <<< "$(wb)"
  [[ -n "${SEED_DONE:-}" ]] && wst="known-finished"      # SEED_DONE=1: the run's end has been seen; do not report it again
  case "$wst" in
    finished) echo "CHANGE: seed run finished according to W&B (last step $wstep)"; exit 0;;
    failed|crashed|killed) echo "CHANGE: seed run is '$wst' according to W&B (last step $wstep)"; exit 0;;
    running) (( wage > STALL_MIN )) && { echo "CHANGE: seed run looks stalled: W&B's last update is step $wstep, $wage min ago"; exit 0; };;
  esac
  fin=""
  while read -r tag name id rest; do
    [[ "$id" == 01* ]] || continue
    st=$(jstate "$id")
    case "$st" in exit=*|canceled) fin="$fin $name:$st";; esac
  done < "$JOBS"
  open=""
  for w in ${WATCH:-}; do
    label=${w%%=*}; target=${w#*=}
    if [[ -f "$target" ]]; then
      left=0; bad=""
      while read -r mt tag id rest; do
        [[ "$id" == 01* ]] || continue
        st=$(jstate "$id")
        case "$st" in exit=0) ;; exit=*|canceled) bad="$bad,$tag:$st";; *) left=$((left + 1));; esac
      done < "$target"
      if (( left == 0 )); then fin="$fin $label:all-finished${bad:+(not ok: ${bad#,})}"; else open="$open $label:$left-left"; fi
    else
      st=$(jstate "$target")
      case "$st" in exit=*|canceled) fin="$fin $label:$st";; *) open="$open $label:$st";; esac
    fi
  done
  [[ -n "$fin" && "$fin" != "$done0" ]] && { echo "CHANGE: eval jobs finished:$fin${open:+ (still open:$open)}"; exit 0; }
  [[ -n "${DEBUG:-}" ]] && echo "pass: comments=$n file=$h319_file sha_same=$([[ "$sha" == "$sha0" ]] && echo y || echo n) prs=${prs:-none} cond=${cond:-none} pods=$pods wandb=$wst/$wstep/${wage}min fin=${fin:-none} open=${open:-none}" >&2
  (( ++passes >= ${MAX_PASSES:-999999} )) && break
  sleep "$SLEEP"
done
echo "NO-CHANGE after ${MAX_HOURS}h: #2115 comments=${n:-?}, seed pods: ${pods:-?}, W&B: ${wst:-?} step ${wstep:-?}, eval jobs finished:${fin:- none}; open:${open:- none}"
