#!/bin/bash
# launch_when_free.sh SLICE WAIT_JOBSET MANIFEST SHA256 NEW_JOBSET OUT_DIR [MAX_HOURS]
#
# Applies MANIFEST once WAIT_JOBSET has Completed and SLICE (a gke-tpu-topology value, e.g. 4x8x8) has no Running or
# Pending pod. Made so that a registered next run starts when its slice frees even if nobody is watching: on
# 2027-01-01 the 8x8x8 stood idle for almost nine hours because the session that was to launch H322 had stopped.
# It launches at most once and only if every guard holds; otherwise it exits with a NOT-LAUNCHED line and changes nothing:
#   - WAIT_JOBSET Failed or missing               -> NOT-LAUNCHED (someone should look before more is started)
#   - SLICE used or claimed by another JobSet     -> NOT-LAUNCHED (no queueing behind somebody else's run)
#   - NEW_JOBSET already exists                   -> NOT-LAUNCHED
#   - MANIFEST's sha256 differs from SHA256 (the checksum registered with the run) -> NOT-LAUNCHED
#   - MAX_HOURS [12] passed                       -> NOT-LAUNCHED
# A cluster that cannot be read (expired login) is waited out. Start it detached and read OUT_DIR/launcher.log:
#   nohup setsid bash launch_when_free.sh ... > /dev/null 2>&1 &
set -u
SLICE=${1:?slice}; WAIT=${2:?jobset to wait for}; MAN=${3:?manifest}; SHA=${4:?sha256}; NEW=${5:?new jobset}; OUT=${6:?out dir}; MAXH=${7:-12}
K="kubectl --context gke_ai2-olmo_us-central2-b_gke-tpu-v4 -n olmo"
mkdir -p "$OUT"; LOG=$OUT/launcher.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
[[ -f $OUT/applied_at.txt ]] && { say "NOT-LAUNCHED: $OUT/applied_at.txt exists (this run was applied before)"; exit 5; }
[[ $(sha256sum "$MAN" | cut -c1-64) == "$SHA" ]] || { say "NOT-LAUNCHED: $MAN does not have the registered sha256"; exit 6; }
say "waiting for $WAIT to complete and $SLICE to be free, to apply $MAN as $NEW (up to ${MAXH}h, pid $$)"
end=$(( $(date +%s) + ${MAXH%.*} * 3600 )); unreadable=0
while (( $(date +%s) < end )); do
  out=$(timeout 60 $K get jobset "$WAIT" -o json 2>&1); rc=$?
  if (( rc != 0 )); then
    if grep -q "NotFound" <<< "$out"; then say "NOT-LAUNCHED: $WAIT does not exist"; exit 3; fi
    (( unreadable++ == 0 )) && say "cluster not readable (rc=$rc); waiting"
    sleep 120; continue
  fi
  (( unreadable > 0 )) && { say "cluster readable again"; unreadable=0; }
  cond=$(python3 -I -c 'import json,sys; print(" ".join(c["type"] for c in json.load(sys.stdin).get("status",{}).get("conditions",[]) if c.get("status")=="True"))' <<< "$out")
  case "$cond" in
    *Failed*) say "NOT-LAUNCHED: $WAIT is Failed"; exit 3;;
    *Completed*) ;;
    *) sleep 120; continue;;
  esac
  users=$(timeout 90 $K get pods -o json 2>/dev/null | python3 -I -c '
import json, sys
d = json.load(sys.stdin); u = {}
for p in d["items"]:
    if p["spec"].get("nodeSelector", {}).get("cloud.google.com/gke-tpu-topology") == sys.argv[1] and p.get("status", {}).get("phase") in ("Running", "Pending"):
        n = p["metadata"].get("labels", {}).get("jobset.sigs.k8s.io/jobset-name", "?"); u[n] = u.get(n, 0) + 1
print(" ".join("%s=%d" % kv for kv in sorted(u.items())) or "FREE")' "$SLICE") || { sleep 120; continue; }
  if [[ "$users" != FREE ]]; then
    # the finished run's own pods may take a moment to leave the Running phase
    if [[ "$users" == "$WAIT="* && "$users" != *" "* ]]; then sleep 30; continue; fi
    say "NOT-LAUNCHED: $SLICE is used by $users"; exit 4
  fi
  if timeout 60 $K get jobset "$NEW" -o name > /dev/null 2>&1; then say "NOT-LAUNCHED: $NEW already exists"; exit 5; fi
  [[ $(sha256sum "$MAN" | cut -c1-64) == "$SHA" ]] || { say "NOT-LAUNCHED: $MAN changed while waiting"; exit 6; }
  timeout 120 $K apply --dry-run=server -f "$MAN" >> "$LOG" 2>&1 || { say "NOT-LAUNCHED: server dry run refused the manifest"; exit 7; }
  date -u +%FT%TZ > "$OUT/applied_at.txt"
  timeout 120 $K apply -f "$MAN" 2>&1 | tee "$OUT/apply.out" >> "$LOG"
  cp "$MAN" "$OUT/" 2>/dev/null; ( cd "$OUT" && sha256sum "$(basename "$MAN")" > SHA256SUMS )
  sleep 45
  timeout 60 $K get jobset "$NEW" -o jsonpath='{.metadata.uid}{"\n"}{.metadata.creationTimestamp}{"\n"}' > "$OUT/jobset_uid.txt" 2>> "$LOG"
  pods=$(timeout 60 $K get pods -l jobset.sigs.k8s.io/jobset-name=$NEW --no-headers 2>/dev/null | awk '{c[$3]++} END {for (k in c) printf "%s=%d ", k, c[k]}')
  say "LAUNCHED $NEW at $(cat "$OUT/applied_at.txt") uid $(head -1 "$OUT/jobset_uid.txt") pods: $pods"
  exit 0
done
say "NOT-LAUNCHED: $WAIT had not completed (or the cluster was not readable) after ${MAXH}h"; exit 8
