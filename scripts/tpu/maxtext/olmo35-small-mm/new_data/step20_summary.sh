#!/bin/bash
# step20_summary.sh JOBSET RUN_NAME NPODS OUT_DIR
# The first-20-updates check of a production run, in the form of runs/h321-vlr-s1/gate20_summary.txt: dropped MoE
# tokens and non-finite probes on one host, skipped rows and tracebacks over every pod, restarts, the learning rates
# in the config log, and the losses of updates 0 to 20. Reads only (kubectl get / logs). Run it once the run has
# passed update 20; it saves the first pod's log as OUT_DIR/step20_pod.log unless that file is already there.
set -u
JS=${1:?jobset}; RUN=${2:?run name}; N=${3:?pods}; OUT=${4:?out dir}
K="kubectl --context gke_ai2-olmo_us-central2-b_gke-tpu-v4 -n olmo"
mkdir -p "$OUT/pod_scan"
pods=$($K get pods -l jobset.sigs.k8s.io/jobset-name=$JS --no-headers -o custom-columns=N:.metadata.name | sort)
first=$(head -1 <<< "$pods")
L=$OUT/step20_pod.log
[[ -s $L ]] || $K logs "$first" > "$L"
last=$(grep -oE "completed step: [0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
# every pod: lines that report a skipped row, a traceback, or a data error count above zero
echo "$pods" | xargs -P 16 -I{} sh -c "$K logs {} 2>/dev/null | grep -E 'Traceback|total_data_errors=[1-9]|[Ss]kipp(ed|ing) row|SMALLMM-(IMAGE-SEED|TEXT-PERM)' > $OUT/pod_scan/{}.txt; true"
bad=$(cat $OUT/pod_scan/*.txt 2>/dev/null | grep -cE 'Traceback|total_data_errors=[1-9]|[Ss]kipp(ed|ing) row')
scanned=$(ls $OUT/pod_scan/*.txt 2>/dev/null | wc -l)
{
  echo "$RUN: first 20 updates (first pod's log saved at $(date -u -r "$L" +'%H:%M UTC %F'), updates 0..$last)"
  echo "MOE-DROPPED lines: $(grep -c 'MOE-DROPPED' "$L"), with dropped != 0: $(grep 'MOE-DROPPED' "$L" | grep -vc 'dropped=0 ')"
  echo "NONFINITE probe lines: $(grep -c 'NONFINITE' "$L"), with total != 0: $(grep 'NONFINITE' "$L" | grep -vc 'total=0 ')"
  echo "skipped-row warnings, data errors or tracebacks over all $scanned pods ($(date -u +'%H:%M UTC')): $bad"
  $K get pods -l jobset.sigs.k8s.io/jobset-name=$JS --no-headers | awk -v n=$N '{c[$3]++; r+=$4} END {printf "restarts: %d; pods Running: %d of %d\n", r, c["Running"], n}'
  for k in learning_rate olmo_connector_lr_scale olmo_vision_lr_scale steps; do
    echo "config $k: $(grep -m1 "Config param $k: " "$L" | sed 's/.*: //')"
  done
  grep -m1 "train args" "$L" | sed 's/^ *//'
  cat $OUT/pod_scan/*.txt 2>/dev/null | grep -oE 'SMALLMM-(IMAGE-SEED|TEXT-PERM).*' | cut -c1-150 | sort | uniq -c
  echo "losses, updates 0..20:"
  grep -oE "completed step: [0-9]+, .*" "$L" | awk -F'[ ,:]+' '{for(i=1;i<=NF;i++) if($i=="loss") {printf "%s:%s ", $3, $(i+1); break}} END {print ""}' | tr ' ' '\n' | awk -F: '$1<=20' | tr '\n' ' '; echo
  echo "seconds per update, updates 10..20: $(grep -oE "completed step: (1[0-9]|20), seconds: [0-9.]+" "$L" | awk '{s+=$NF; n++} END {if (n) printf "%.2f (mean of %d)", s/n, n}')"
} | tee "$OUT/gate20_summary.txt"
