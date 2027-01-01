#!/bin/bash
# skip_tally.sh JOBSET OUT_DIR [INTERVAL_S=1500] [MAX_HOURS=40]
# A running record of the rows a run's data loader skips (plus tracebacks and data-error counters above zero). Pods keep
# only the last part of their logs (about 10 MB: 40 minutes to 2 hours of a run) and nothing else counts these lines, so
# at the end of a run the count for the whole run is gone unless something collected it on the way.
# Every INTERVAL_S this reads the recent log of the pods that host data loaders and adds the new lines to
# OUT_DIR/skips.txt (one event per line, "pod: log line", sorted and unique); OUT_DIR/skips_summary.txt has the count per
# dataset class. Loader pods are found once: the pods whose log has an olmOCR-mix build line ("pages kept"); all pods if
# none has one any more. PODS="a b c" in the environment names them instead. Read-only on the cluster (kubectl get/logs).
# Ends after the poll that follows the JobSet reaching a terminal state, when the JobSet is gone, or after MAX_HOURS.
set -u
JS=${1:?jobset}; OUT=${2:?out dir}; INT=${3:-1500}; MAXH=${4:-40}
K="kubectl --context gke_ai2-olmo_us-central2-b_gke-tpu-v4 -n olmo"
PAT='Traceback|total_data_errors=[1-9]|[Ss]kipp(ed|ing) row'
mkdir -p "$OUT"; LOG=$OUT/skip_tally.log; RAW=$OUT/skips.txt; touch "$RAW"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
end=$(( $(date +%s) + MAXH * 3600 )); since=""; gone=0; unread_since=""
say "start: jobset $JS, every ${INT}s, up to ${MAXH}h, pid $$"
pods=${PODS:-}
while (( $(date +%s) < end )); do
  state=$($K get jobsets.jobset.x-k8s.io "$JS" -o jsonpath='{.status.terminalState}' 2>&1); rc=$?
  if (( rc != 0 )); then
    if grep -q "NotFound" <<< "$state"; then gone=$((gone + 1)); (( gone >= 3 )) && { say "jobset gone: stop"; break; }
    else [[ -z $unread_since ]] && { unread_since=$(date -u +%FT%TZ); say "cluster unreadable: ${state:0:120}"; }; fi
    sleep 300; continue
  fi
  gone=0
  if [[ -n $unread_since ]]; then say "cluster readable again (unreadable since $unread_since): lines older than the pods' kept logs in that gap are not counted"; unread_since=""; since=""; fi
  if [[ -z $pods ]]; then
    all=$($K get pods -l jobset.sigs.k8s.io/jobset-name=$JS --no-headers -o custom-columns=N:.metadata.name 2>/dev/null | sort)
    pods=$(echo "$all" | xargs -P 16 -I{} sh -c "$K logs {} 2>/dev/null | grep -q -m1 'pages kept' && echo {}" | sort | tr '\n' ' ')
    if [[ -z ${pods// /} ]]; then
      # no build line yet (still starting) or already rotated away: before the first update wait, afterwards read every pod
      if $K logs "$(head -1 <<< "$all")" --tail=2000 2>/dev/null | grep -q "completed step"; then pods=$(tr '\n' ' ' <<< "$all"); say "no pod has a build line left: reading all $(wc -w <<< "$pods") pods"
      else pods=""; say "no loader pod yet"; sleep 300; continue; fi
    else say "loader pods: $pods"; fi
  fi
  n0=$(wc -l < "$RAW")
  for p in $pods; do
    $K logs "$p" $since 2>/dev/null | grep -E "$PAT" | sed "s/^/${p##*slice-}: /"
  done > "$OUT/.poll.tmp"
  cat "$RAW" "$OUT/.poll.tmp" | sort -u > "$OUT/.raw.tmp" && mv "$OUT/.raw.tmp" "$RAW"; rm -f "$OUT/.poll.tmp"
  n1=$(wc -l < "$RAW")
  { echo "$JS: loader events recorded up to $(date -u +'%H:%M UTC %F') ($n1 lines; polls every ${INT}s)"
    echo "skipped rows by dataset class:"; grep -oE '[A-Za-z0-9_]+: skipp(ed|ing) row' "$RAW" | sed 's/: skipp.*//' | sort | uniq -c | sort -rn
    echo "tracebacks: $(grep -c Traceback "$RAW"); data-error counters above zero: $(grep -cE 'total_data_errors=[1-9]' "$RAW")"
  } > "$OUT/skips_summary.txt"
  (( n1 != n0 )) && say "poll: $((n1 - n0)) new lines, $n1 in all"
  since="--since=$((INT + 900))s"
  [[ -n $state ]] && { say "jobset $state: last poll done, stop"; break; }
  sleep "$INT"
done
say "end"
